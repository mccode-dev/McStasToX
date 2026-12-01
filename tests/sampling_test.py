# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Mccode-dev contributors (https://github.com/mccode-dev)
"""Tests for weighted event sampling."""

import numpy as np
import pytest

from mcstastox import PoissonSampling, ReservoirSampling, sample_event_chunks


def test_sampling_is_weighted_and_returns_unit_weights():
    result = sample_event_chunks(
        [
            {
                "p": np.array([1.0, 3.0]),
                "id": np.array([10, 20]),
            }
        ],
        ReservoirSampling(n_samples=1000, seed=42),
    )

    assert result["p"].shape == (1000,)
    np.testing.assert_array_equal(result["p"], np.ones(1000))
    assert 0.65 < np.mean(result["id"] == 20) < 0.85
    assert result.total_weight == 4.0
    assert result.total_weight_variance == 10.0
    assert result.effective_duration == 250.0
    assert result.effective_duration_variance == 39062.5


def test_sampling_uses_custom_weight_key():
    result = sample_event_chunks(
        [
            {
                "weight": np.array([1.0, 3.0]),
                "id": np.array([10, 20]),
            }
        ],
        ReservoirSampling(n_samples=1000, seed=42, weight_key="weight"),
    )

    assert "p" not in result
    np.testing.assert_array_equal(result["weight"], np.ones(1000))
    assert result.total_weight == 4.0
    assert result.total_weight_variance == 10.0
    assert result.effective_duration == 250.0
    assert result.effective_duration_variance == 39062.5


def test_sampling_handles_chunks_and_ordering():
    result = sample_event_chunks(
        [
            {"p": np.array([1.0, 0.0]), "id": np.array([0, 1])},
            {"p": np.array([1.0]), "id": np.array([2])},
        ],
        ReservoirSampling(n_samples=20, seed=3, ordered=True),
    )

    assert np.all(np.diff(result["id"]) >= 0)
    assert set(result["id"]).issubset({0, 2})


def test_sampling_with_no_positive_weights_is_empty():
    result = sample_event_chunks(
        [{"p": np.zeros(3), "id": np.array([1, 2, 3])}],
        ReservoirSampling(n_samples=5, seed=1),
    )

    assert result["p"].size == 0
    assert result["id"].size == 0
    assert result.effective_duration is None


@pytest.mark.parametrize("kwargs", [{"n_samples": 0}, {"n_samples": -1}])
def test_sampling_settings_reject_invalid_sample_size(kwargs):
    with pytest.raises(ValueError, match="positive integer"):
        ReservoirSampling(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": 1, "seed": True},
        {"n_samples": 1, "ordered": 1},
    ],
)
def test_sampling_settings_reject_invalid_field_types(kwargs):
    with pytest.raises(TypeError):
        ReservoirSampling(**kwargs)


@pytest.mark.parametrize("weight_key", [None, 1, ""])
def test_sampling_settings_reject_invalid_weight_key(weight_key):
    with pytest.raises((TypeError, ValueError)):
        ReservoirSampling(n_samples=1, weight_key=weight_key)


def test_sampling_rejects_negative_weights():
    with pytest.raises(ValueError, match="not be negative"):
        sample_event_chunks(
            [{"p": np.array([1.0, -1.0]), "id": np.array([1, 2])}],
            ReservoirSampling(n_samples=2),
        )


def test_sampling_rejects_event_chunk_without_weights():
    with pytest.raises(
        ValueError, match="Event chunk 0 must contain a 'p' array of event weights"
    ):
        sample_event_chunks(
            [{"id": np.array([1, 2])}],
            ReservoirSampling(n_samples=2),
        )


def test_sampling_rejects_event_chunk_without_custom_weight_key():
    with pytest.raises(
        ValueError,
        match="Event chunk 0 must contain a 'weight' array of event weights",
    ):
        sample_event_chunks(
            [{"id": np.array([1, 2])}],
            ReservoirSampling(n_samples=2, weight_key="weight"),
        )


def _poisson_input(n=20_000):
    rng = np.random.default_rng(0)
    return {
        "p": rng.exponential(0.5, n),  # count rates in 1/s
        "id": np.arange(n),
    }


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"measurement_time": 0}, ValueError),
        ({"measurement_time": -1.0}, ValueError),
        ({"measurement_time": float("inf")}, ValueError),
        ({"measurement_time": True}, TypeError),
        ({"measurement_time": "60"}, TypeError),
        ({"measurement_time": 1, "seed": 1.5}, TypeError),
        ({"measurement_time": 1, "weight_key": ""}, ValueError),
    ],
)
def test_poisson_settings_reject_invalid_values(kwargs, error):
    with pytest.raises(error):
        PoissonSampling(**kwargs)


def test_poisson_sampling_count_follows_total_rate_and_duration_is_exact():
    data = _poisson_input()
    time = 3.0
    result = sample_event_chunks([data], PoissonSampling(time, seed=4))
    expected = data["p"].sum() * time
    assert abs(len(result["id"]) - expected) < 5 * np.sqrt(expected)
    np.testing.assert_array_equal(result["p"], np.ones(len(result["id"])))
    assert result.total_weight == pytest.approx(data["p"].sum())
    assert result.total_weight_variance == pytest.approx(np.sum(data["p"] ** 2))
    assert result.effective_duration == time
    assert result.effective_duration_variance == 0.0


def test_poisson_sampling_keeps_input_order_and_repeats_high_rates():
    data = {"p": np.array([0.0, 50.0, 0.0, 50.0]), "id": np.array([1, 2, 3, 4])}
    result = sample_event_chunks([data], PoissonSampling(1.0, seed=1))
    ids = result["id"]
    assert set(ids) == {2, 4}
    assert np.all(np.diff(ids) >= 0)
    assert np.sum(ids == 2) > 1


def test_poisson_sampling_does_not_depend_on_chunking():
    data = _poisson_input(1000)
    settings = PoissonSampling(2.0, seed=11)
    whole = sample_event_chunks([data], settings)
    chunks = [
        {key: values[start : start + 77] for key, values in data.items()}
        for start in range(0, 1000, 77)
    ]
    split = sample_event_chunks(chunks, settings)
    np.testing.assert_array_equal(whole["id"], split["id"])
    unseeded = sample_event_chunks([data], PoissonSampling(2.0))
    assert not np.array_equal(whole["id"], unseeded["id"])


def test_poisson_sampling_empty_input_and_invalid_weights():
    empty = sample_event_chunks([], PoissonSampling(5.0))
    assert dict(empty) == {}
    assert empty.effective_duration == 5.0
    with pytest.raises(ValueError, match="negative"):
        sample_event_chunks(
            [{"p": np.array([-1.0]), "id": np.array([1])}], PoissonSampling(1.0)
        )
    with pytest.raises(ValueError, match="finite"):
        sample_event_chunks(
            [{"p": np.array([np.nan]), "id": np.array([1])}], PoissonSampling(1.0)
        )
    with pytest.raises(ValueError, match="'w' array"):
        sample_event_chunks(
            [{"p": np.array([1.0])}], PoissonSampling(1.0, weight_key="w")
        )


def test_deprecated_sampling_settings_name_still_works():
    import mcstastox

    with pytest.warns(FutureWarning, match="use mcstastox.ReservoirSampling"):
        legacy = mcstastox.SamplingSettings
    assert legacy is ReservoirSampling
    with pytest.warns(FutureWarning):
        from mcstastox import SamplingSettings
    assert SamplingSettings(n_samples=3, seed=1) == ReservoirSampling(3, seed=1)
    with pytest.raises(AttributeError):
        _ = mcstastox.NoSuchName
