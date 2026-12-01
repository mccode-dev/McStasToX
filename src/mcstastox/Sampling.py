# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Mccode-dev contributors (https://github.com/mccode-dev)
"""Streaming weighted event sampling utilities.

Two sampling models turn weighted McStas events into unit-weight events:

- :class:`ReservoirSampling` draws a fixed number of events. The reservoir
  update is adapted from the WRSWRSKIP algorithm used by
  `stream_sampling_mcstas <https://github.com/aaronfinke/stream_sampling_mcstas>`_.
- :class:`PoissonSampling` simulates a measurement of a given duration by
  Poisson thinning, one chunk at a time.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

import numpy as np


def _sample_positive_binomial(
    rng: np.random.Generator, n: int, probability: float
) -> int:
    """Sample ``Binomial(n, probability)`` conditioned on being positive."""
    if probability >= 1.0:
        return n

    zero_probability = (1.0 - probability) ** n
    if zero_probability < 0.5:
        count = 0
        while count == 0:
            count = int(rng.binomial(n, probability))
        return count

    # Rejection is slow when a positive draw is rare. Invert the small tail
    # instead, using unnormalized probabilities to avoid a second division.
    if zero_probability == 1.0:
        return 1
    target = rng.random() * (1.0 - zero_probability)
    mass = n * probability * (1.0 - probability) ** (n - 1)
    cumulative = mass
    count = 1
    while target > cumulative and count < n:
        mass *= (n - count) / (count + 1) * probability / (1.0 - probability)
        count += 1
        cumulative += mass
    return count


def _check_seed_and_weight_key(seed: object, weight_key: object) -> None:
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
    ):
        raise TypeError("seed must be an integer or None")
    if not isinstance(weight_key, str):
        raise TypeError("weight_key must be a string")
    if not weight_key:
        raise ValueError("weight_key must not be empty")


@dataclass(frozen=True)
class ReservoirSampling:
    """Draw a fixed number of unit-weight events from weighted events.

    Events are drawn with probability proportional to their weight, using
    weighted reservoir sampling with replacement. Every sampled event has unit
    weight, and an input event may occur more than once in the result. The
    whole sample is kept in memory, and it is written after all input has been
    read.

    When the weights are count rates, the sample corresponds to a measurement
    of ``n_samples / sum(weights)`` seconds, reported as the effective
    duration.

    Parameters
    ----------
    n_samples:
        Number of unit-weight events to produce.
    seed:
        Seed for reproducible sampling. The same seed gives the same events
        for the same input file, settings and read batch size.
    ordered:
        Return the sampled events in the order they were read, instead of in
        random order. This is not time order.
    weight_key:
        Name of the event variable holding the weights.
    """

    n_samples: int
    seed: int | None = None
    ordered: bool = False
    weight_key: str = "p"

    def __post_init__(self) -> None:
        if isinstance(self.n_samples, bool) or not isinstance(
            self.n_samples, (int, np.integer)
        ):
            raise TypeError("n_samples must be a positive integer")
        if self.n_samples <= 0:
            raise ValueError("n_samples must be a positive integer")
        _check_seed_and_weight_key(self.seed, self.weight_key)
        if not isinstance(self.ordered, bool):
            raise TypeError("ordered must be a bool")


@dataclass(frozen=True)
class PoissonSampling:
    """Simulate a measurement of a given duration from count-rate weights.

    Each input event with weight ``w`` (a count rate in 1/s) appears ``k``
    times in the output, where ``k`` is drawn from a Poisson distribution with
    mean ``w * measurement_time``. Most events appear zero or one time, and an
    event with a high rate can appear several times. This is Poisson thinning:
    the number of output events is random, about ``sum(weights) *
    measurement_time``.

    Every event is decided on its own, so events are written chunk by chunk as
    they are read. Memory does not grow with the number of output events.
    Output events keep the order in which they were read.

    Parameters
    ----------
    measurement_time:
        Duration of the simulated measurement in seconds. It is reported as
        the effective duration.
    seed:
        Seed for reproducible sampling. The same seed gives the same events
        for the same input file and settings, regardless of chunk sizes.
    weight_key:
        Name of the event variable holding the weights.

    Examples
    --------
    >>> import mcstastox as mx
    >>> events = mx.event_source(component_name="detector", variables=("id", "t"))
    >>> one_minute = events.sample(mx.PoissonSampling(measurement_time=60, seed=1))
    """

    measurement_time: float
    seed: int | None = None
    weight_key: str = "p"

    def __post_init__(self) -> None:
        if isinstance(self.measurement_time, bool) or not isinstance(
            self.measurement_time, (int, float, np.integer, np.floating)
        ):
            raise TypeError("measurement_time must be a number of seconds")
        if not math.isfinite(self.measurement_time) or self.measurement_time <= 0:
            raise ValueError("measurement_time must be positive and finite")
        _check_seed_and_weight_key(self.seed, self.weight_key)


SamplingModel = Union[ReservoirSampling, PoissonSampling]  # noqa: UP007
SAMPLING_MODELS = (ReservoirSampling, PoissonSampling)


class SampledEventData(dict[str, np.ndarray]):
    """Sampled event arrays and metadata from the input event stream.

    The mapping is keyed by event-variable names and contains one-dimensional
    NumPy arrays. All arrays have the same length, and values at the same array
    index belong to the same event. The keys are not limited to a fixed set:
    normal McStas event data commonly contains ``"p"``, ``"t"``, and ``"id"``,
    while any requested extra event variables are retained under their original
    names.

    For a non-empty result produced by :func:`sample_event_chunks`, the array
    named by ``weight_key`` contains unit weights. The sampler requires that
    key in each input chunk, but an empty input stream produces an empty
    mapping, and an input stream with no positive weights produces empty
    arrays.

    ``total_weight`` and ``total_weight_variance`` are metadata attributes, not
    entries in the mapping. The latter is the sum of squared input weights and
    is used when propagating the uncertainty of the effective duration.

    :param event_data: Event-variable names mapped to aligned NumPy arrays.
    :param total_weight: Sum of the input event weights.
    :param total_weight_variance: Sum of squared input event weights.
    :param weight_key: Name of the array containing the event weights.

    The object behaves like a regular dictionary, so event arrays can be
    accessed with expressions such as ``sampled["id"]``. The
    :attr:`effective_duration` and :attr:`effective_duration_variance`
    properties expose derived metadata for count-rate input data.
    """

    def __init__(
        self,
        event_data: dict[str, np.ndarray],
        total_weight: float,
        total_weight_variance: float,
        weight_key: str = "p",
        measurement_time: float | None = None,
    ):
        super().__init__(event_data)
        self.total_weight = total_weight
        self.total_weight_variance = total_weight_variance
        self.weight_key = weight_key
        self.measurement_time = measurement_time

    @property
    def effective_duration(self) -> float | None:
        """Return the duration represented by the unit-weight sample in seconds.

        This is defined when the input weights represent a count rate. For
        :class:`PoissonSampling` it is the requested measurement time. For
        :class:`ReservoirSampling` it is
        ``number of sampled events / total input weight``.
        """
        if self.measurement_time is not None:
            return float(self.measurement_time)
        n_events = len(self.get(self.weight_key, ()))
        if n_events == 0 or self.total_weight <= 0:
            return None
        return n_events / self.total_weight

    @property
    def effective_duration_variance(self) -> float | None:
        """Return the propagated variance of :attr:`effective_duration`.

        Zero for :class:`PoissonSampling`, whose duration is exact.
        """
        if self.measurement_time is not None:
            return 0.0
        duration = self.effective_duration
        if duration is None:
            return None
        return duration**2 * self.total_weight_variance / self.total_weight**2


def _checked_chunk(
    event_data: dict[str, np.ndarray], weight_key: str
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    arrays = {key: np.asarray(values) for key, values in event_data.items()}
    weights = arrays[weight_key]
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError("Event arrays must be one-dimensional")
    if any(len(values) != len(weights) for values in arrays.values()):
        raise ValueError("Event arrays must have the same length")
    if not np.all(np.isfinite(weights)):
        raise ValueError("Event weights must be finite")
    if np.any(weights < 0):
        raise ValueError("Event weights must not be negative")
    return arrays, weights


class PoissonThinner:
    """Apply :class:`PoissonSampling` to event chunks one at a time.

    Each call to :meth:`thin` returns the thinned chunk with unit weights and
    adds the chunk's weights to :attr:`total_weight` and
    :attr:`total_weight_variance`. Random numbers are drawn event by event in
    input order, so the result does not depend on how the input is chunked.
    """

    def __init__(self, settings: PoissonSampling):
        self.settings = settings
        self._rng = np.random.default_rng(settings.seed)
        self.total_weight = 0.0
        self.total_weight_variance = 0.0

    def thin(self, event_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return the thinned events of one chunk, each with weight one."""
        weight_key = self.settings.weight_key
        if weight_key not in event_data:
            raise ValueError(
                f"Event chunk must contain a {weight_key!r} array of event weights"
            )
        arrays, weights = _checked_chunk(event_data, weight_key)
        weights = weights.astype(np.float64, copy=False)
        self.total_weight += float(weights.sum())
        self.total_weight_variance += float(np.dot(weights, weights))
        counts = self._rng.poisson(weights * self.settings.measurement_time)
        rows = np.repeat(np.arange(len(weights)), counts)
        thinned = {key: values[rows] for key, values in arrays.items()}
        thinned[weight_key] = np.ones(len(rows), dtype=np.float64)
        return thinned


class _WeightedEventSampler:
    """Weighted reservoir sampler for dictionaries of event arrays."""

    def __init__(self, settings: ReservoirSampling):
        self._n_samples = settings.n_samples
        self._rng = np.random.default_rng(settings.seed)
        self._ordered = settings.ordered
        self._weight_key = settings.weight_key
        self._total_weight = 0.0
        self._total_weight_variance = 0.0
        self._skip_weight = 0.0
        self._seen_events = 0
        self._reservoir: dict[str, np.ndarray] | None = None
        self._positions: np.ndarray | None = None
        self._keys: tuple[str, ...] | None = None
        self._has_samples = False

    def _initialize(self, event_data: dict[str, np.ndarray]) -> None:
        self._keys = tuple(event_data)
        self._reservoir = {
            key: np.empty(self._n_samples, dtype=np.asarray(values).dtype)
            for key, values in event_data.items()
        }
        if self._ordered:
            self._positions = np.empty(self._n_samples, dtype=np.int64)

    def _replace(
        self, event_data: dict[str, np.ndarray], index: int, count: int
    ) -> None:
        if self._reservoir is None or self._keys is None:
            self._initialize(event_data)

        if count == 0:
            return

        slots = self._rng.choice(self._n_samples, size=count, replace=False)
        for key in self._keys:
            self._reservoir[key][slots] = event_data[key][index]
        if self._positions is not None:
            self._positions[slots] = self._seen_events + index
        self._has_samples = True

    def add(self, event_data: dict[str, np.ndarray]) -> None:
        """Consume one chunk of event data."""
        arrays, weights = _checked_chunk(event_data, self._weight_key)

        if self._reservoir is None:
            self._initialize(arrays)

        positive = np.flatnonzero(weights > 0)
        if positive.size:
            positive_weights = weights[positive].astype(np.float64, copy=False)
            cumulative = np.cumsum(positive_weights, dtype=np.float64)
            previous_weight = self._total_weight
            self._total_weight_variance += float(
                np.dot(positive_weights, positive_weights)
            )

            for offset, index in enumerate(positive):
                event_weight = float(positive_weights[offset])
                event_total = previous_weight + float(cumulative[offset])
                if self._skip_weight <= event_total:
                    probability = event_weight / event_total
                    count = _sample_positive_binomial(
                        self._rng, self._n_samples, probability
                    )
                    self._replace(arrays, int(index), count)
                    self._skip_weight = event_total * np.exp(
                        self._rng.exponential() / self._n_samples
                    )

            self._total_weight = previous_weight + float(cumulative[-1])

        self._seen_events += len(weights)

    def result(self) -> SampledEventData:
        """Return sampled event arrays with unit weights."""
        if self._reservoir is None or self._keys is None:
            return SampledEventData(
                {},
                self._total_weight,
                self._total_weight_variance,
                self._weight_key,
            )

        result = {key: values.copy() for key, values in self._reservoir.items()}
        if not self._has_samples:
            return SampledEventData(
                {key: values[:0] for key, values in result.items()},
                self._total_weight,
                self._total_weight_variance,
                self._weight_key,
            )
        if self._positions is not None:
            order = np.argsort(self._positions, kind="stable")
            result = {key: values[order] for key, values in result.items()}
        result[self._weight_key] = np.ones(self._n_samples, dtype=np.float64)
        return SampledEventData(
            result,
            self._total_weight,
            self._total_weight_variance,
            self._weight_key,
        )


def sample_event_chunks(
    event_chunks: Iterable[dict[str, np.ndarray]], settings: SamplingModel
) -> SampledEventData:
    """Sample weighted event dictionaries without collecting the input stream.

    The input dictionaries must contain a one-dimensional array named by
    ``settings.weight_key`` and all other arrays must have the same length.
    The input is read once; only the sampled result is kept in memory.

    Parameters
    ----------
    event_chunks:
        Iterable of event dictionaries.
    settings:
        A :class:`ReservoirSampling` or :class:`PoissonSampling`.

    Returns
    -------
    :
        Sampled events with unit weights, plus the input weight sums.
    """
    if isinstance(settings, PoissonSampling):
        thinner = PoissonThinner(settings)
        parts = [thinner.thin(chunk) for chunk in event_chunks]
        data = (
            {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            if parts
            else {}
        )
        return SampledEventData(
            data,
            thinner.total_weight,
            thinner.total_weight_variance,
            settings.weight_key,
            measurement_time=settings.measurement_time,
        )
    if not isinstance(settings, ReservoirSampling):
        raise TypeError("settings must be a ReservoirSampling or PoissonSampling")

    sampler = _WeightedEventSampler(settings)
    for chunk_index, event_data in enumerate(event_chunks):
        if settings.weight_key not in event_data:
            raise ValueError(
                f"Event chunk {chunk_index} must contain a "
                f"{settings.weight_key!r} array of event weights"
            )
        sampler.add(event_data)
    return sampler.result()
