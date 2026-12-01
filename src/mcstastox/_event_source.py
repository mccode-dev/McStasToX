# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Mccode-dev contributors (https://github.com/mccode-dev)
"""Source specifications and row-preserving projections for NeXus writing.

Event iteration delegates to the existing McStas reader. Sampling is deliberately
not executed here: a writer must call ``sample_event_chunks`` once per shared
sampled EventSource, then apply its columns to aligned output batches. The reader
loads a row block's full table width, and the sampler retains its complete sample.
Neither interface promises a fixed byte budget or read-batch-independent seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import islice
from numbers import Number
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any

import h5py
import numpy as np
from numpy.typing import DTypeLike

from .LoadFile import Data
from .ReadNeXus import McStasNeXus, _validate_chunk_size
from .Sampling import (
    SAMPLING_MODELS,
    PoissonSampling,
    ReservoirSampling,
    SamplingModel,
)

__all__ = [
    "ChunkOperation",
    "ColumnOperation",
    "EventColumn",
    "EventSource",
    "EventTransform",
    "SourceContext",
    "event_source",
]


class SourceContext:
    """Read access to a McStas file, passed to :meth:`NodeProxy.set_from` callbacks.

    Use it as a context manager to inspect a file yourself::

        with SourceContext("simulation/mccode.h5") as source:
            print(source.read_text("/entry1/instrument/name", selection=0))

    Parameters
    ----------
    source:
        A full file path, an open ``mcstastox.Read`` object, another
        ``SourceContext``, or ``None`` for no source.
    entry_number:
        Entry of a scan file to read, starting at 1. Only for paths.

    Notes
    -----
    ``source.read(path)`` uses absolute paths anywhere in the file.
    ``source.entry.read("title")`` reads relative to the selected entry
    (``/entry1`` by default). ``source.raw`` is the ``h5py.File`` and
    ``source.mcstas`` the McStas reader.
    """

    def __init__(
        self,
        source: Data | SourceContext | str | PathLike[str] | None,
        *,
        entry_number: int | None = None,
    ) -> None:
        if entry_number is not None:
            if isinstance(entry_number, bool) or not isinstance(entry_number, int):
                raise TypeError("entry_number must be an integer or None")
            if entry_number < 1:
                raise ValueError("entry_number must be positive")
        self._owned = False
        self._data: Data | None
        if isinstance(source, SourceContext):
            self._data = source._data
        elif isinstance(source, Data) or source is None:
            self._data = source
        elif isinstance(source, (str, PathLike)):
            path = Path(source)
            self._data = Data(
                path.parent,
                filename=path.name,
                entry_number=1 if entry_number is None else entry_number,
            )
            self._owned = True
        else:
            raise TypeError(
                "source must be a Read/Data, SourceContext, full path, or None"
            )
        if self._data is not None:
            self._require_data()
            if not self._owned and entry_number is not None:
                if entry_number != self.mcstas.entry_number:
                    raise ValueError(
                        f"Borrowed source selects {self.entry_name}; "
                        f"entry_number={entry_number} conflicts with that entry"
                    )

    def _require_data(self) -> Data:
        if self._data is None:
            raise ValueError("This operation requires a source; source is None")
        if not self._data.file.id.valid:
            raise ValueError("The source file is closed")
        return self._data

    @property
    def raw(self) -> h5py.File:
        """The file-wide HDF5 handle, not redirected to the selected entry."""
        return self._require_data().file

    @property
    def mcstas(self) -> McStasNeXus:
        return self._require_data().file_object

    @property
    def entry_name(self) -> str:
        return self.mcstas.entry_name

    @property
    def entry(self) -> _EntryAccessor:
        return _EntryAccessor(self)

    def _dataset(self, path: Any) -> h5py.Dataset:
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError("File-wide source paths must be absolute HDF5 paths")
        dataset = self.raw[path]
        if not isinstance(dataset, h5py.Dataset):
            raise TypeError(f"Source path {path!r} is not a dataset")
        return dataset

    def read(self, path: str, selection: Any = ()) -> Any:
        """Read a dataset from anywhere in the McStas file into memory.

        Values keep their stored dtype; text stays as bytes (use
        :meth:`read_text` to decode).

        Parameters
        ----------
        path:
            Absolute path, for example ``"/entry1/simulation/name"``.
        selection:
            NumPy/h5py index. ``()`` (default) reads everything; an integer
            removes an axis, a slice keeps it.

        Returns
        -------
        :
            The selected values. Use :meth:`iter_dataset` for large data.
        """
        return self._dataset(path)[selection]

    def read_text(self, path: str, selection: Any = ()) -> Any:
        """Read a text dataset and decode it as UTF-8.

        Parameters
        ----------
        path:
            Absolute path of a string dataset.
        selection:
            NumPy/h5py index; ``()`` reads everything.

        Returns
        -------
        :
            A ``str`` or an array of ``str``. Numbers stored as text are
            not parsed.
        """
        dataset = self._dataset(path)
        if h5py.check_string_dtype(dataset.dtype) is None:
            raise TypeError(f"Source path {path!r} is not a text dataset")
        return dataset.asstr(encoding="utf-8")[selection]

    def iter_dataset(
        self, path: str, *, read_chunk_size: int = 100_000, selection: Any = ()
    ) -> Iterator[Any]:
        """Read a large dataset in batches of rows.

        Parameters
        ----------
        path:
            Absolute path of the dataset.
        read_chunk_size:
            Rows per batch along the first selected axis.
        selection:
            Integers and positive-step slices; ``()`` selects everything.

        Yields
        ------
        :
            Consecutive batches of the selection.
        """
        _validate_chunk_size(read_chunk_size, allow_none=False)
        dataset = self._dataset(path)
        if dataset.shape is None:
            raise ValueError(f"Cannot iterate null dataset {path!r}")
        indices = selection if isinstance(selection, tuple) else (selection,)
        ellipses = sum(index is Ellipsis for index in indices)
        missing = dataset.ndim - len(indices) + ellipses
        if ellipses > 1 or missing < 0:
            raise IndexError("Invalid dataset selection rank")
        expanded: list[Any] = []
        for index in indices:
            expanded.extend([slice(None)] * missing if index is Ellipsis else [index])
        if not ellipses:
            expanded.extend([slice(None)] * missing)
        axis = None
        for dimension, (index, size) in enumerate(
            zip(expanded, dataset.shape, strict=True)
        ):
            if isinstance(index, (int, np.integer)) and not isinstance(
                index, (bool, np.bool_)
            ):
                if not -size <= index < size:
                    raise IndexError("Dataset selection index is out of range")
                expanded[dimension] = int(index) % size
            elif isinstance(index, slice):
                start, stop, step = index.indices(size)
                if step < 1:
                    raise ValueError("Dataset iteration requires positive slice steps")
                expanded[dimension] = slice(start, stop, step)
                if axis is None:
                    axis = dimension
            else:
                raise TypeError("Dataset iteration supports only integers and slices")
        if axis is None:
            yield dataset[tuple(expanded)]
            return
        rows = expanded[axis]
        for offset in range(
            0, len(range(rows.start, rows.stop, rows.step)), read_chunk_size
        ):
            self._require_data()
            expanded[axis] = slice(
                rows.start + offset * rows.step,
                min(rows.stop, rows.start + (offset + read_chunk_size) * rows.step),
                rows.step,
            )
            yield dataset[tuple(expanded)]

    def close(self) -> None:
        """Close the McStas file if this context opened it.

        A borrowed ``Read`` object or context is left open.
        """
        if self._owned and self._data is not None:
            self._data.close()

    def __enter__(self) -> SourceContext:  # noqa: PYI034 (Python 3.10)
        if self._data is not None:
            self._require_data()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


@dataclass(frozen=True)
class _EntryAccessor:
    _context: SourceContext

    @property
    def raw(self) -> h5py.Group:
        return self._context.raw[self._context.entry_name]

    def _path(self, path: Any) -> str:
        if not isinstance(path, str) or not path or path.startswith("/"):
            raise ValueError("Entry source paths must be nonempty relative HDF5 paths")
        if ".." in path.split("/"):
            raise ValueError("Entry source paths cannot contain '..'")
        return f"/{self._context.entry_name}/{path}"

    def read(self, path: str, selection: Any = ()) -> Any:
        return self._context.read(self._path(path), selection=selection)

    def read_text(self, path: str, selection: Any = ()) -> Any:
        return self._context.read_text(self._path(path), selection=selection)

    def iter_dataset(
        self, path: str, *, read_chunk_size: int = 100_000, selection: Any = ()
    ) -> Iterator[Any]:
        return self._context.iter_dataset(
            self._path(path), read_chunk_size=read_chunk_size, selection=selection
        )


def _names(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a string, list, or tuple of strings")
    if not value:
        raise ValueError(f"{name} must not be empty")
    if any(
        not isinstance(item, str) or not item or any(c.isspace() for c in item)
        for item in value
    ):
        raise ValueError(f"{name} must contain nonempty single-token strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(value)


def _numeric_dtype(dtype: DTypeLike) -> np.dtype:
    result = np.dtype(dtype)
    if result.kind not in "iufc":
        raise TypeError(f"Expected a numeric dtype, got {result}")
    return result


def _event_arrays(chunk: Mapping[str, Any]) -> dict[str, np.ndarray]:
    arrays = {key: np.asarray(value) for key, value in chunk.items()}
    if any(value.ndim != 1 for value in arrays.values()):
        raise ValueError("Event arrays must be one-dimensional")
    if len({len(value) for value in arrays.values()}) > 1:
        raise ValueError("Event arrays must have the same row count")
    return arrays


@dataclass(frozen=True, repr=False)
class ChunkOperation:
    """Record of one preprocessing or transform callback.

    Found in :attr:`WriteReport.preprocessing` and
    :attr:`DestinationResult.chunk_operations`.

    Attributes
    ----------
    callback:
        The user function.
    schema:
        Declared output columns and dtypes.
    inputs:
        Input column names for a transform; ``None`` for preprocessing.
    label:
        The user's ``description``.
    """

    callback: Callable[[dict[str, np.ndarray]], Mapping[str, Any]]
    schema: Mapping[str, DTypeLike]
    inputs: tuple[str, ...] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if not callable(self.callback):
            raise TypeError("callback must be callable")
        if not isinstance(self.schema, Mapping):
            raise TypeError(
                "schema must be a mapping of variable names to numeric dtypes"
            )
        _names(tuple(self.schema), "schema variables")
        object.__setattr__(
            self,
            "schema",
            MappingProxyType(
                {key: _numeric_dtype(value) for key, value in self.schema.items()}
            ),
        )
        if self.inputs is not None:
            object.__setattr__(self, "inputs", _names(self.inputs, "inputs"))
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("description must be a string or None")

    def apply(
        self,
        chunk: Mapping[str, np.ndarray],
        *,
        allow_filter: bool = False,
        context: str = "Chunk transform",
    ) -> dict[str, np.ndarray]:
        try:
            names = tuple(chunk) if self.inputs is None else self.inputs
            private = {}
            for name in names:
                private[name] = chunk[name].copy()
                private[name].flags.writeable = False
            result = self.callback(private)
            if not isinstance(result, Mapping):
                raise TypeError(
                    "Chunk callback must return a dictionary matching its schema"
                )
            if set(result) != set(self.schema):
                raise ValueError(
                    "Chunk callback output keys must exactly match its schema"
                )
            arrays = _event_arrays(result)
            count = len(next(iter(chunk.values())))
            actual = len(next(iter(arrays.values())))
            if (allow_filter and actual > count) or (
                not allow_filter and actual != count
            ):
                rule = "not exceed" if allow_filter else "preserve"
                raise ValueError(f"Chunk callback must {rule} the input row count")
            return {
                name: _checked_cast(arrays[name], dtype)
                for name, dtype in self.schema.items()
            }
        except (ValueError, TypeError, KeyError, OverflowError, RuntimeError) as error:
            raise type(error)(f"{context} ({self.description}): {error}") from error
        except Exception as error:
            raise RuntimeError(f"{context} ({self.description}): {error}") from error

    @property
    def description(self) -> str:
        name = getattr(self.callback, "__name__", "")
        text = "custom callback" + (
            f" {name[:60]}" if name and name != "<lambda>" else ""
        )
        if self.label is not None:
            text += f" (user description: {self.label[:100]})"
        schema = ", ".join(
            f"{key[:40]}: {dtype}" for key, dtype in islice(self.schema.items(), 5)
        )
        if len(self.schema) > 5:
            schema += f", ... ({len(self.schema) - 5} more)"
        return f"{text}; declared output schema={{{schema}}}"

    def __repr__(self) -> str:
        return f"ChunkOperation({self.description})"


@dataclass(frozen=True, eq=False, repr=False)
class EventSource:
    """A description of McStas events to read, created by :func:`event_source`.

    ``events[name]`` returns an :class:`EventColumn`. :meth:`preprocess`,
    :meth:`sample` and :meth:`transform` return new objects; a source is
    never modified. Two separate source objects are read and sampled
    independently, even with identical settings.

    Attributes
    ----------
    variables:
        McStas variables requested.
    sampling:
        The :class:`ReservoirSampling`, or ``None``.
    weight_key:
        The weight column, or ``None`` if not yet chosen.
    """

    component_name: str | tuple[str, ...] | None = None
    variables: tuple[str, ...] = ("p", "t", "id")
    read_chunk_size: int = 100_000
    filter_zeros: bool = False
    weight_key: str | None = None
    sampling: SamplingModel | None = None
    preprocessors: tuple[ChunkOperation, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", _names(self.variables, "variables"))
        if self.component_name is not None:
            names = _names(self.component_name, "component_name")
            if not isinstance(self.component_name, str):
                object.__setattr__(self, "component_name", names)
        _validate_chunk_size(self.read_chunk_size, allow_none=False)
        if not isinstance(self.filter_zeros, bool):
            raise TypeError("filter_zeros must be a bool")
        if self.weight_key is not None:
            _names(self.weight_key, "weight_key")
            if not isinstance(self.weight_key, str):
                raise TypeError("weight_key must be a string or None")
        if self.sampling is not None and not isinstance(self.sampling, SAMPLING_MODELS):
            raise TypeError("sampling must be a ReservoirSampling or PoissonSampling")
        if self.sampling is not None:
            if self.weight_key is None:
                object.__setattr__(self, "weight_key", self.sampling.weight_key)
            elif self.sampling.weight_key != self.weight_key:
                raise ValueError(
                    f"ReservoirSampling.weight_key={self.sampling.weight_key!r} "
                    f"differs from the source weight_key={self.weight_key!r}; "
                    "an event source has one weight column, so pass the same "
                    "weight_key to event_source() and ReservoirSampling()"
                )
        object.__setattr__(self, "preprocessors", tuple(self.preprocessors))
        for stage in self.preprocessors:
            if not isinstance(stage, ChunkOperation) or stage.inputs is not None:
                raise TypeError("preprocessors must be complete-schema ChunkOperations")
            if self.sampling is not None:
                weight = self.sampling.weight_key
                if weight not in stage.schema:
                    raise ValueError(
                        f"Preprocessing schema must retain sampling weight {weight!r}"
                    )
                if stage.schema[weight].kind not in "iuf":
                    raise TypeError("Preprocessed sampling weights must be real")

    @property
    def _weight(self) -> str:
        return "p" if self.weight_key is None else self.weight_key

    @property
    def required_variables(self) -> tuple[str, ...]:
        """Variables actually read, including a hidden weight column."""
        variables = list(self.variables)
        uses_weight = self.sampling is not None or self.filter_zeros
        if uses_weight and self._weight not in variables:
            variables.append(self._weight)
        return tuple(variables)

    def sample(self, settings: SamplingModel) -> EventSource:
        """Turn weighted McStas events into unit-weight events.

        Two sampling models are available:

        - :class:`ReservoirSampling` draws a fixed number of events, with
          probability proportional to their weight and with replacement. The
          whole sample is kept in memory and written after all input is read.
        - :class:`PoissonSampling` simulates a measurement of a given duration:
          each event appears a Poisson-distributed number of times with mean
          ``weight * measurement_time``. Events are written chunk by chunk.

        With either model, all columns of the sampled source stay aligned, and
        every destination bound to the sampled source receives the same events.

        Parameters
        ----------
        settings:
            The sampling model and its options. Its ``weight_key`` must match
            the source's ``weight_key`` if that was set in :func:`event_source`.

        Returns
        -------
        :
            A new, sampled source. The original is unchanged.

        Raises
        ------
        ValueError
            If this source is already sampled, if the weight keys differ, or
            if a preprocessing stage drops the weight column.

        Examples
        --------
        >>> events = event_source(component_name="detector", variables=("id", "t"))
        >>> fixed = events.sample(ReservoirSampling(n_samples=100_000, seed=1))
        >>> one_minute = events.sample(PoissonSampling(measurement_time=60, seed=1))
        """
        if not isinstance(settings, SAMPLING_MODELS):
            raise TypeError("settings must be a ReservoirSampling or PoissonSampling")
        if self.sampling is not None:
            raise ValueError(
                "This source is already sampled; call sample() on the unsampled "
                "source instead"
            )
        return replace(self, sampling=settings)

    @property
    def execution_source(self) -> EventSource:
        return self

    def transform(
        self,
        callback: Callable[[dict[str, np.ndarray]], Mapping[str, Any]],
        *,
        inputs: tuple[str, ...],
        schema: Mapping[str, DTypeLike],
        description: str | None = None,
    ) -> EventTransform:
        """Compute new columns from several columns, after sampling.

        Use this for calculations that need more than one column, such as
        a pixel-dependent time correction. The callback gets one batch of
        rows at a time and must return the same number of rows in the same
        order. For a single column, :meth:`EventColumn.map` is simpler. To
        drop or derive events *before* sampling, use :meth:`preprocess`.

        Parameters
        ----------
        callback:
            ``callback(columns) -> dict``. ``columns`` maps each name in
            ``inputs`` to a read-only array. Return a dict with exactly the
            keys of ``schema``, each a one-dimensional array with the input
            number of rows.
        inputs:
            Names of the columns passed to the callback.
        schema:
            Output column names and their numeric dtypes. Only these columns
            are available from the transform.
        description:
            Free text shown in summaries and error messages.

        Returns
        -------
        :
            A transform; index it with an output name to get a column.
        """
        return EventTransform(
            self, ChunkOperation(callback, schema, inputs, description)
        )

    def preprocess(
        self,
        callback: Callable[[dict[str, np.ndarray]], Mapping[str, Any]],
        *,
        schema: Mapping[str, DTypeLike],
        description: str | None = None,
    ) -> EventSource:
        """Derive columns or drop events before sampling.

        Use this when events must be accepted or rejected before sampling,
        for example to assign pixel IDs from positions and drop events
        outside the detector. The weights of kept events must be passed
        through unchanged, so the sampler sees the accepted intensity.

        Parameters
        ----------
        callback:
            ``callback(columns) -> dict``. ``columns`` holds all columns
            of the stage as read-only arrays: the raw event variables for
            the first stage, the previous stage's output after that. Return
            a dict with exactly the keys of ``schema``. Arrays must be
            one-dimensional, of equal length, at most the input length,
            and in input order. Rows may be dropped; they may not be
            duplicated or reordered.
        schema:
            Output column names and numeric dtypes. It must include the
            sampling weight if the source will be sampled.
        description:
            Free text shown in summaries and error messages.

        Returns
        -------
        :
            A new, unsampled source.

        Raises
        ------
        ValueError
            If this source is already sampled.
        """
        if self.sampling is not None:
            raise ValueError("preprocess must be called before sample")
        stage = ChunkOperation(callback, schema, label=description)
        return replace(self, preprocessors=(*self.preprocessors, stage))

    @property
    def output_variables(self) -> tuple[str, ...]:
        """Column names available as ``events[name]``.

        The requested variables, or the schema of the last preprocessing stage.
        A weight column read only for sampling is not included.
        """
        return (
            tuple(self.preprocessors[-1].schema)
            if self.preprocessors
            else self.variables
        )

    def _processed_schema(self, raw: Mapping[str, np.dtype]) -> dict[str, np.dtype]:
        return dict(self.preprocessors[-1].schema if self.preprocessors else raw)

    def _inspect(
        self, context: SourceContext
    ) -> tuple[McStasNeXus, list[str], dict[str, np.dtype], int]:
        if not isinstance(context, SourceContext):
            raise TypeError("Event access requires a SourceContext")
        reader = context.mcstas
        if self.component_name is None:
            components = list(reader.get_components_with_ids())
        else:
            components = list(_names(self.component_name, "component_name"))
        dtype = None
        count = 0
        for component in components:
            info = reader.get_info_entry(component)
            tokens = reader.get_component_variables(component).rstrip(" ").split(" ")
            if any(not token or any(c.isspace() for c in token) for token in tokens):
                raise ValueError(
                    f"Component {component!r} variables must be space-separated tokens"
                )
            if len(set(tokens)) != len(tokens):
                raise ValueError(
                    f"Component {component!r} has duplicate event variables"
                )
            for variable in self.required_variables:
                if variable not in tokens:
                    raise ValueError(
                        f"Component {component!r} has no exact event variable "
                        f"{variable!r}"
                    )
            if "events" not in info or not isinstance(info["events"], h5py.Dataset):
                raise ValueError(f"Component {component!r} has no events dataset")
            events = info["events"]
            if (
                events.shape is None
                or events.ndim != 2
                or events.shape[1] != len(tokens)
            ):
                raise ValueError(
                    f"Component {component!r} events must be a 2D table with "
                    f"{len(tokens)} columns; got {events.shape}"
                )
            if events.dtype.kind not in "iufc":
                raise TypeError(
                    f"Component {component!r} event table must have a numeric dtype; "
                    f"got {events.dtype}"
                )
            table_dtype = events.dtype
            if self.sampling is not None and table_dtype.kind == "c":
                raise TypeError(
                    f"Component {component!r} sampling weights must be real"
                )
            if dtype is not None and dtype != table_dtype:
                raise ValueError(
                    f"Component {component!r} event dtype {table_dtype} differs from "
                    f"{dtype}; mixed source table dtypes are not supported"
                )
            dtype = table_dtype
            count += events.shape[0]
        if dtype is None:
            raise ValueError(
                "No event components selected; an event schema is unavailable"
            )
        return reader, components, dict.fromkeys(self.required_variables, dtype), count

    def schema(self, context: SourceContext) -> dict[str, np.dtype]:
        """Return the column dtypes this source produces.

        Reads metadata only; no events are read and no callbacks run.

        Parameters
        ----------
        context:
            An open :class:`SourceContext` for the McStas file.
        """
        return self._processed_schema(self.raw_schema(context))

    def raw_schema(self, context: SourceContext) -> dict[str, np.dtype]:
        """Return the dtypes of the raw McStas variables this source reads.

        Includes hidden dependencies such as the weight column.
        """
        return self._inspect(context)[2]

    def row_count(self, context: SourceContext) -> int | None:
        """Return the number of input events before sampling.

        ``None`` when ``filter_zeros`` or preprocessing makes the count
        unknown until the events are read.
        """
        count = self._inspect(context)[3]
        return None if self.filter_zeros or self.preprocessors else count

    def iter_chunks(self, context: SourceContext) -> Iterator[dict[str, np.ndarray]]:
        """Read the events in batches, after filtering and preprocessing.

        This does not sample. It is useful for checking a preprocessing
        callback on real data.

        Yields
        ------
        :
            Dicts mapping column names to equally long arrays.
        """
        reader, components, schema, _ = self._inspect(context)
        chunks = reader.iter_event_data(
            list(schema), component_name=components, chunk_size=self.read_chunk_size
        )
        while True:
            context._require_data()
            try:
                chunk = next(chunks)
            except StopIteration:
                return
            arrays = _event_arrays(chunk)
            if any(variable not in arrays for variable in schema):
                raise ValueError("Reader chunk is missing required event variables")
            if self.filter_zeros:
                nonzero = arrays[self._weight] != 0
                if not np.any(nonzero):
                    continue
                arrays = {key: values[nonzero] for key, values in arrays.items()}
            for index, stage in enumerate(self.preprocessors, 1):
                arrays = stage.apply(
                    arrays, allow_filter=True, context=f"Preprocessing stage {index}"
                )
            yield arrays

    def __getitem__(self, variable: str) -> EventColumn:
        return EventColumn(self, variable)

    @property
    def description(self) -> str:
        components = "components with pixel IDs"
        if self.component_name is not None:
            names = _names(self.component_name, "component_name")
            components = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
        variables = ", ".join(self.variables[:5]) + (
            ", ..." if len(self.variables) > 5 else ""
        )
        result = (
            f"events from {components}; variables=({variables}); "
            f"read_chunk_size={self.read_chunk_size}; filter_zeros={self.filter_zeros}"
        )
        if self.filter_zeros:
            result += f" (weight_key={self._weight!r})"
        for index, stage in enumerate(self.preprocessors[:3], 1):
            result += f"; preprocessing {index}: {stage.description}"
        if len(self.preprocessors) > 3:
            result += f"; ... ({len(self.preprocessors) - 3} more preprocessing stages)"
        settings = self.sampling
        if isinstance(settings, ReservoirSampling):
            result = (
                f"weighted sample requested={settings.n_samples}, "
                f"seed={settings.seed}, ordered={settings.ordered}, "
                f"weight_key={settings.weight_key!r}; {result}"
            )
        elif isinstance(settings, PoissonSampling):
            result = (
                f"Poisson sample for {settings.measurement_time:g} s, "
                f"seed={settings.seed}, weight_key={settings.weight_key!r}; {result}"
            )
        return result

    def __repr__(self) -> str:
        return f"EventSource({self.description})"


def event_source(
    *,
    component_name: str | list[str] | tuple[str, ...] | None = None,
    variables: str | list[str] | tuple[str, ...] = ("p", "t", "id"),
    read_chunk_size: int = 100_000,
    filter_zeros: bool = False,
    weight_key: str | None = None,
) -> EventSource:
    """Describe which McStas events to read.

    This opens nothing. Bind columns of the source, ``events["t"]``, to output
    datasets with :meth:`NodeProxy.copy_from`; the events are read during
    :func:`write_nexus`. All bindings to the same source object share a single
    read, and, if the source is sampled, the same sampled events.

    Parameters
    ----------
    component_name:
        McStas component name, or a list of names whose events are read one
        after the other. ``None`` selects every component that records pixel
        IDs.
    variables:
        McStas event variables to read, for example ``("id", "t")``. Names are
        used exactly as stored by McStas.
    read_chunk_size:
        Events read per batch.
    filter_zeros:
        Drop events whose weight is zero before any other processing.
    weight_key:
        Name of the weight variable, used by ``filter_zeros`` and sampling.
        Defaults to ``"p"``, or to the ``weight_key`` of the
        :class:`ReservoirSampling` passed to :meth:`EventSource.sample`.

    Returns
    -------
    :
        An event source.

    Examples
    --------
    >>> events = event_source(component_name="detector", variables=("id", "t"))
    >>> sampled = events.sample(ReservoirSampling(n_samples=10_000, seed=42))
    """
    return EventSource(
        component_name=tuple(component_name)
        if isinstance(component_name, list)
        else component_name,
        variables=_names(variables, "variables"),
        read_chunk_size=read_chunk_size,
        filter_zeros=filter_zeros,
        weight_key=weight_key,
    )


def _real_scalar(value: Any, name: str) -> int | float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a finite real numeric scalar")
    scalar = int(array) if array.dtype.kind in "iu" else float(array)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _checked_cast(values: Any, dtype: DTypeLike) -> np.ndarray:
    """Check range/integrality; a declared floating dtype permits precision loss."""
    dtype = _numeric_dtype(dtype)
    array = np.asarray(values)
    if array.dtype.kind == "O":
        if any(not isinstance(value, Number) for value in array.flat):
            raise TypeError("Column results must contain numeric values")
        if dtype.kind != "c" and any(
            isinstance(value, (complex, np.complexfloating)) for value in array.flat
        ):
            raise TypeError("Cannot cast complex column values to a real dtype")
    elif array.dtype.kind not in "iufc":
        raise TypeError("Column results must contain numeric values")
    if dtype.kind != "c" and array.dtype.kind == "c":
        raise TypeError("Cannot cast complex column values to a real dtype")
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        if array.dtype.kind == "O":
            for value in array.flat:
                try:
                    integer = int(value)
                except (ValueError, OverflowError, TypeError) as error:
                    raise ValueError(
                        "Integer columns require finite integral values"
                    ) from error
                if integer != value:
                    raise ValueError(
                        "Integer columns require integral values, not fractional values"
                    )
                if not limits.min <= integer <= limits.max:
                    raise OverflowError(f"Column values are out of range for {dtype}")
        elif array.size:
            if array.dtype.kind == "f" and (
                not np.all(np.isfinite(array)) or np.any(array != np.trunc(array))
            ):
                raise ValueError("Integer columns require finite integral values")
            # Python integers avoid float64 rounding of int64/uint64 limits.
            if int(array.min()) < limits.min or int(array.max()) > limits.max:
                raise OverflowError(f"Column values are out of range for {dtype}")
    try:
        with np.errstate(over="raise", invalid="raise"):
            return array.astype(dtype, copy=False)
    except (FloatingPointError, OverflowError) as error:
        raise OverflowError(f"Column values overflow {dtype}") from error


# Dimension and decimal exponent relative to seconds/metres. No general unit algebra.
_UNITS = {
    "s": ("time", 0),
    "ms": ("time", -3),
    "us": ("time", -6),
    "ns": ("time", -9),
    "ps": ("time", -12),
    "m": ("length", 0),
    "cm": ("length", -2),
    "mm": ("length", -3),
    "um": ("length", -6),
    "nm": ("length", -9),
    "angstrom": ("length", -10),
    "A": ("length", -10),
}


@dataclass(frozen=True, eq=False, repr=False)
class ColumnOperation:
    """Record of one :class:`EventColumn` step, such as a unit conversion.

    Attributes
    ----------
    kind:
        ``"scale"``, ``"offset"``, ``"convert_units"``, ``"map_values"``
        or ``"map"``.
    parameters:
        The step's arguments.
    dtype:
        Declared output dtype, or ``None``.
    """

    kind: str
    parameters: Mapping[str, Any]
    dtype: np.dtype | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"scale", "offset", "convert_units", "map_values", "map"}:
            raise ValueError(f"Unknown column operation {self.kind!r}")
        parameters = dict(self.parameters)
        if self.kind == "map_values":
            parameters["mapping"] = MappingProxyType(
                {
                    key: value.item()
                    if isinstance(value, (np.ndarray, np.generic))
                    else value
                    for key, value in parameters["mapping"].items()
                }
            )
        object.__setattr__(self, "parameters", MappingProxyType(parameters))
        if self.dtype is not None:
            object.__setattr__(self, "dtype", _numeric_dtype(self.dtype))
        elif self.kind in {"map", "map_values"}:
            raise TypeError("Mapping operations require an explicit numeric dtype")

    def output_dtype(self, input_dtype: DTypeLike) -> np.dtype:
        dtype = _numeric_dtype(input_dtype)
        if self.dtype is not None:
            return self.dtype
        value = self.parameters["value" if self.kind == "offset" else "factor"]
        inferred = np.result_type(dtype, np.asarray(value).dtype)
        if dtype.kind in "iu" and isinstance(value, int) and inferred.kind == "f":
            if dtype.kind == "u" and value >= 0:
                return np.result_type(dtype, np.min_scalar_type(value))
            raise TypeError(
                "Integer arithmetic needs an explicit dtype for this mixed range"
            )
        return inferred

    @property
    def description(self) -> str:
        params = self.parameters
        if self.kind == "scale":
            text = f"scale by {params['factor']}"
        elif self.kind == "offset":
            text = f"offset by {params['value']}"
        elif self.kind == "convert_units":
            text = (
                f"convert {params['from_unit']} to {params['to_unit']} "
                f"(multiply by {params['factor']:g})"
            )
        elif self.kind == "map_values":
            text = (
                f"value mapping ({len(params['mapping'])} entries, "
                f"missing={params['missing']})"
            )
        else:
            name = getattr(params["callback"], "__name__", "")
            text = "custom callback" + (
                f" {name}" if name and name != "<lambda>" else ""
            )
            if params["description"] is not None:
                text += f" ({params['description']})"
        return text + (f"; dtype={self.dtype}" if self.dtype is not None else "")

    def __repr__(self) -> str:
        return f"ColumnOperation({self.description})"


@dataclass(frozen=True, eq=False, repr=False)
class EventTransform:
    """Columns computed from several event columns after sampling.

    Created by :meth:`EventSource.transform`. ``transform[name]``
    returns an :class:`EventColumn`. A transform object used by several
    destinations is computed once per batch.
    """

    source: EventSource | EventTransform
    operation: ChunkOperation

    def __post_init__(self) -> None:
        if not isinstance(self.source, (EventSource, EventTransform)):
            raise TypeError("source must be an event source or chunk transform")
        if (
            not isinstance(self.operation, ChunkOperation)
            or self.operation.inputs is None
        ):
            raise TypeError("Chunk transforms require declared input variables")
        for name in self.operation.inputs:
            if name not in self.source.output_variables:
                raise KeyError(
                    f"Chunk transform input {name!r} is not declared by its source"
                )
        if self.sampling is not None:
            dtype = self.operation.schema.get(self.sampling.weight_key)
            if dtype is not None and dtype.kind not in "iuf":
                raise TypeError("Transformed sampled weights must be real unit weights")

    @property
    def execution_source(self) -> EventSource:
        return self.source.execution_source

    @property
    def sampling(self) -> SamplingModel | None:
        return self.execution_source.sampling

    @property
    def output_variables(self) -> tuple[str, ...]:
        return tuple(self.operation.schema)

    @property
    def chunk_operations(self) -> tuple[ChunkOperation, ...]:
        previous = (
            self.source.chunk_operations
            if isinstance(self.source, EventTransform)
            else ()
        )
        return (*previous, self.operation)

    def _processed_schema(self, raw: Mapping[str, np.dtype]) -> dict[str, np.dtype]:
        return dict(self.operation.schema)

    def transform(
        self,
        callback: Callable[[dict[str, np.ndarray]], Mapping[str, Any]],
        *,
        inputs: tuple[str, ...],
        schema: Mapping[str, DTypeLike],
        description: str | None = None,
    ) -> EventTransform:
        """Chain another multi-column transform on this transform's output.

        See :meth:`EventSource.transform`; ``inputs`` refers to this
        transform's output names.
        """
        return EventTransform(
            self, ChunkOperation(callback, schema, inputs, description)
        )

    def apply(
        self,
        chunk: Mapping[str, np.ndarray],
        *,
        cache: dict[EventTransform, dict[str, np.ndarray]] | None = None,
    ) -> dict[str, np.ndarray]:
        if cache is not None and self in cache:
            return cache[self]
        upstream = (
            self.source.apply(chunk, cache=cache)
            if isinstance(self.source, EventTransform)
            else chunk
        )
        arrays = self.operation.apply(upstream)
        if self.sampling is not None and self.sampling.weight_key in arrays:
            if not np.all(arrays[self.sampling.weight_key] == 1):
                raise ValueError(
                    "Chunk transforms of sampled weights must preserve unit weights"
                )
        if cache is not None:
            cache[self] = arrays
        return arrays

    def __getitem__(self, variable: str) -> EventColumn:
        return EventColumn(self, variable)

    @property
    def description(self) -> str:
        return f"chunk transform: {self.operation.description}"

    def __repr__(self) -> str:
        return f"EventTransform({self.description})"


@dataclass(frozen=True, eq=False, repr=False)
class EventColumn:
    """One event column, with optional conversions applied in order.

    Returned by ``events[name]``. Each method returns a new column::

        events["t"].convert_units("s", "us", dtype="float64")

    The conversions run after sampling, batch by batch.
    """

    source: EventSource | EventTransform
    variable: str
    operations: tuple[ColumnOperation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.source, (EventSource, EventTransform)):
            raise TypeError("source must be an EventSource or EventTransform")
        if self.variable not in self.source.output_variables:
            raise KeyError(
                f"Variable {self.variable!r} is not declared by this EventSource"
            )
        object.__setattr__(self, "operations", tuple(self.operations))
        for operation in self.operations:
            if not isinstance(operation, ColumnOperation):
                raise TypeError("operations must contain ColumnOperation descriptors")
            if (
                self.source.sampling is not None
                and self.variable == self.source.sampling.weight_key
            ):
                identity = (
                    operation.kind in {"scale", "convert_units"}
                    and operation.parameters["factor"] == 1
                ) or (operation.kind == "offset" and operation.parameters["value"] == 0)
                if not identity:
                    raise ValueError(
                        "Transforms of sampled weights must preserve unit weights"
                    )

    def _append(
        self, kind: str, params: Mapping[str, Any], dtype: DTypeLike | None
    ) -> EventColumn:
        operation = ColumnOperation(
            kind, params, None if dtype is None else _numeric_dtype(dtype)
        )
        return EventColumn(self.source, self.variable, (*self.operations, operation))

    def scale(self, factor: float, *, dtype: DTypeLike | None = None) -> EventColumn:
        """Multiply the column by a constant.

        Parameters
        ----------
        factor:
            Finite real number.
        dtype:
            Output dtype of this step. Integer outputs reject fractional
            values and values out of range. By default NumPy's result type.
        """
        return self._append("scale", {"factor": _real_scalar(factor, "factor")}, dtype)

    def offset(self, value: float, *, dtype: DTypeLike | None = None) -> EventColumn:
        """Add a constant to the column.

        Parameters
        ----------
        value:
            Finite real number.
        dtype:
            Output dtype of this step. Integer outputs reject fractional
            values and values out of range. By default NumPy's result type.
        """
        return self._append("offset", {"value": _real_scalar(value, "offset")}, dtype)

    def convert_units(
        self, from_unit: str, to_unit: str, *, dtype: DTypeLike | None = None
    ) -> EventColumn:
        """Convert the values between two units of time or length.

        Supported units are ``s``, ``ms``, ``us``, ``ns``, ``ps`` and
        ``m``, ``cm``, ``mm``, ``um``, ``nm``, ``angstrom`` (or ``A``).
        The destination's ``units`` attribute is not changed; set it with
        ``units=`` on :meth:`NexusRecipe.add_dataset`.

        Parameters
        ----------
        from_unit, to_unit:
            Unit of the input values and of the output.
        dtype:
            Output dtype of this step. Integer outputs reject fractional
            values and values out of range. By default NumPy's result type.

        Examples
        --------
        >>> events = event_source(component_name="detector", variables=("t",))
        >>> time_us = events["t"].convert_units("s", "us", dtype="float64")
        """
        if from_unit not in _UNITS or to_unit not in _UNITS:
            raise ValueError(
                f"Unsupported unit conversion {from_unit!r} to {to_unit!r}"
            )
        dimension, exponent = _UNITS[from_unit]
        target_dimension, target_exponent = _UNITS[to_unit]
        if dimension != target_dimension:
            raise ValueError(f"Unit dimension mismatch: {from_unit!r} to {to_unit!r}")
        if (
            self.target_unit is not None
            and _UNITS[self.target_unit] != _UNITS[from_unit]
        ):
            raise ValueError(
                f"Previous conversion declares {self.target_unit!r}, not {from_unit!r}"
            )
        return self._append(
            "convert_units",
            {
                "from_unit": from_unit,
                "to_unit": to_unit,
                "factor": 10.0 ** (exponent - target_exponent),
            },
            dtype,
        )

    def map_values(
        self,
        mapping: Mapping[Any, Any],
        *,
        dtype: DTypeLike,
        missing: str = "error",
    ) -> EventColumn:
        """Replace values using a lookup table, for example to renumber pixels.

        Parameters
        ----------
        mapping:
            Dict from input values to output values. Keys must match
            exactly; no rounding is applied.
        dtype:
            Output dtype. Required.
        missing:
            ``"error"`` (default) fails on a value that is not a key;
            ``"keep"`` passes it through unchanged.

        Examples
        --------
        >>> events = event_source(component_name="detector", variables=("id",))
        >>> pixels = events["id"].map_values({0: 1001, 1: 1002}, dtype="int64")
        """
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping of numeric values")
        if missing not in {"error", "keep"}:
            raise ValueError("missing must be 'error' or 'keep'")
        if dtype is None:
            raise TypeError("map_values requires an explicit numeric dtype")
        dtype = _numeric_dtype(dtype)
        for key, value in mapping.items():
            _real_scalar(key, "mapping key")
            if np.ndim(value) != 0:
                raise ValueError("Mapping values must be numeric scalars")
            _checked_cast(np.asarray(value, dtype=object), dtype)
        return self._append(
            "map_values", {"mapping": mapping, "missing": missing}, dtype
        )

    def map(
        self,
        callback: Callable[[np.ndarray], Any],
        *,
        dtype: DTypeLike,
        description: str | None = None,
    ) -> EventColumn:
        """Apply your own function to the column.

        Parameters
        ----------
        callback:
            ``callback(values) -> array`` receiving a read-only batch and
            returning the same number of values in the same order.
        dtype:
            Output dtype. Required.
        description:
            Free text shown in summaries and error messages.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        if dtype is None:
            raise TypeError("map requires an explicit numeric dtype")
        if description is not None and not isinstance(description, str):
            raise TypeError("description must be a string or None")
        return self._append(
            "map", {"callback": callback, "description": description}, dtype
        )

    def output_dtype(self, input_dtype: DTypeLike) -> np.dtype:
        """Resolve schema without data access or callback execution."""
        dtype = _numeric_dtype(input_dtype)
        for operation in self.operations:
            dtype = operation.output_dtype(dtype)
        return dtype

    @property
    def execution_source(self) -> EventSource:
        return self.source.execution_source

    @property
    def chunk_operations(self) -> tuple[ChunkOperation, ...]:
        return (
            self.source.chunk_operations
            if isinstance(self.source, EventTransform)
            else ()
        )

    def apply(
        self,
        chunk_dict: Mapping[str, Any],
        *,
        cache: dict[EventTransform, dict[str, np.ndarray]] | None = None,
    ) -> np.ndarray:
        if isinstance(self.source, EventTransform):
            chunk_dict = self.source.apply(chunk_dict, cache=cache)
        arrays = _event_arrays(chunk_dict)
        values = arrays[self.variable]
        _numeric_dtype(values.dtype)
        count = len(values)
        for operation in self.operations:
            params = operation.parameters
            dtype = operation.output_dtype(values.dtype)
            if operation.kind == "map":
                result = np.asarray(params["callback"](values.copy()))
            elif operation.kind == "map_values":
                mapping = params["mapping"]
                result = np.empty(count, dtype=object)
                for index, value in enumerate(values):
                    if value in mapping:
                        result[index] = mapping[value]
                    elif params["missing"] == "keep":
                        result[index] = value
                    else:
                        raise ValueError(
                            f"Missing mapping for variable {self.variable!r}: {value!r}"
                        )
            else:
                value = params["value" if operation.kind == "offset" else "factor"]
                operand = values
                if values.dtype.kind in "iu" and (
                    isinstance(value, int) or float(value).is_integer()
                ):
                    # Python integers prevent NumPy's fixed-width arithmetic wrapping.
                    operand, value = values.astype(object), int(value)
                elif values.dtype.kind in "iu" and dtype.kind in "iu":
                    operand, value = values.astype(object), Fraction(value)
                else:
                    computation_dtype = np.result_type(
                        values.dtype,
                        np.asarray(value).dtype,
                        dtype if dtype.kind in "fc" else values.dtype,
                    )
                    operand = values.astype(computation_dtype, copy=False)
                with np.errstate(over="raise", invalid="raise"):
                    try:
                        result = (
                            operand + value
                            if operation.kind == "offset"
                            else operand * value
                        )
                    except FloatingPointError as error:
                        raise OverflowError(
                            f"Column {self.variable!r} arithmetic overflow"
                        ) from error
            if result.ndim != 1 or len(result) != count:
                raise ValueError(
                    f"Transform of {self.variable!r} must preserve "
                    "one-dimensional row count"
                )
            values = _checked_cast(result, dtype)
        return values

    @property
    def target_unit(self) -> str | None:
        unit = None
        for operation in self.operations:
            if operation.kind == "convert_units":
                unit = operation.parameters["to_unit"]
            elif operation.kind in {"map", "map_values"}:
                unit = None
        return unit

    @property
    def description(self) -> str:
        steps = [self.source.description, self.variable]
        steps.extend(operation.description for operation in self.operations)
        return " -> ".join(steps)

    def __repr__(self) -> str:
        return f"EventColumn({self.description})"
