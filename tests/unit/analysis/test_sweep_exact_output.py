# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The memory-saving forms of the sweep helpers give byte-identical output.

Each reference below is the earlier, allocation-heavier form of the helper.
Outputs are compared as raw bytes, so a change of summation order, dtype or
signed zero fails the test.
"""

from __future__ import annotations

import numpy as np
import pytest
from pytest import param

from aiperf.analysis.sweepline import _step_lookup, _sweep_line_cumsum
from aiperf.analysis.sweepline_stats import _segment_stats


def _reference_sweep_line_cumsum(
    timestamps: np.ndarray, deltas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    event_type = (deltas > 0).astype(np.int8)
    order = np.lexsort((event_type, timestamps))
    vals = np.cumsum(deltas[order])
    if len(vals) > 0:
        magnitude = np.abs(vals)
        max_abs = float(np.max(magnitude))
        if max_abs > 0.0:
            vals[magnitude < 1e-9 * max_abs] = 0.0
    return timestamps[order], vals


def _reference_step_lookup(
    event_ts: np.ndarray, event_vals: np.ndarray, query_ts: np.ndarray
) -> np.ndarray:
    idx = np.searchsorted(event_ts, query_ts, side="right").astype(np.intp) - 1
    return np.where(idx >= 0, event_vals[np.clip(idx, 0, len(event_vals) - 1)], 0.0)


def _reference_percentiles(val: np.ndarray, dur: np.ndarray) -> list[float]:
    order = np.argsort(val)
    sorted_val = val[order]
    cum_dur = np.cumsum(dur[order])
    cum_dur /= cum_dur[-1]
    indices = np.searchsorted(cum_dur, [0.50, 0.90, 0.95, 0.99])
    np.minimum(indices, len(sorted_val) - 1, out=indices)
    return sorted_val[indices].tolist()


def _same_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _events(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Paired +/- events on a coarse grid, so ties, zero rates and -0.0 occur.

    The grid step is 256 ns because that is the float64 spacing at 1.7e18 ns;
    a smaller step would round away and make every start tie.
    """
    starts = rng.integers(0, 50, n) * 256.0 + 1.7e18
    ends = starts + rng.integers(0, 5, n) * 256.0
    rates = rng.choice([0.0, -0.0, 1.0, 0.1, 3.3e-7, 12.5], n) * rng.random(n)
    return np.concatenate([starts, ends]), np.concatenate([rates, -rates])


SEEDS = range(200)


def test_sweep_line_cumsum_random_events_match_reference_bytes() -> None:
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ts, deltas = _events(rng, int(rng.integers(0, 300)))
        got_ts, got_vals = _sweep_line_cumsum(ts.copy(), deltas.copy())
        ref_ts, ref_vals = _reference_sweep_line_cumsum(ts, deltas)
        assert _same_bytes(got_ts, ref_ts), f"seed {seed}"
        assert _same_bytes(got_vals, ref_vals), f"seed {seed}"


@pytest.mark.parametrize(
    "deltas",
    [
        param(np.array([1, -1, 2, -2], dtype=np.int64), id="int64"),
        param(np.array([1, -1, 2, -2], dtype=np.int32), id="int32"),
        param(np.array([True, False, True, True]), id="bool"),
        param(np.array([1.0, -1.0, 2.0, -2.0], dtype=np.float32), id="float32"),
    ],
)  # fmt: skip
def test_sweep_line_cumsum_non_float64_deltas_match_reference_bytes(
    deltas: np.ndarray,
) -> None:
    ts = np.array([1.0, 3.0, 2.0, 4.0])
    got_ts, got_vals = _sweep_line_cumsum(ts.copy(), deltas.copy())
    ref_ts, ref_vals = _reference_sweep_line_cumsum(ts, deltas)
    assert _same_bytes(got_ts, ref_ts)
    assert _same_bytes(got_vals, ref_vals)


def test_step_lookup_random_queries_match_reference_bytes() -> None:
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 200))
        event_ts = np.sort(rng.integers(0, 40, n).astype(np.float64))
        event_vals = rng.choice([0.0, -0.0, 1.5, -2.25, np.nan], n)
        query_ts = np.sort(
            rng.integers(-5, 45, int(rng.integers(0, 300))).astype(np.float64)
        )
        assert _same_bytes(
            _step_lookup(event_ts, event_vals, query_ts),
            _reference_step_lookup(event_ts, event_vals, query_ts),
        ), f"seed {seed}"


@pytest.mark.parametrize(
    "event_vals",
    [
        param(np.array([1, 2, 3], dtype=np.int64), id="int64"),
        param(np.array([True, False, True]), id="bool"),
        param(np.array([1.0, 2.0, 3.0], dtype=np.float32), id="float32"),
    ],
)  # fmt: skip
def test_step_lookup_non_float64_values_match_reference_bytes(
    event_vals: np.ndarray,
) -> None:
    event_ts = np.array([1.0, 2.0, 3.0])
    query_ts = np.array([0.0, 1.0, 2.5, 4.0])
    assert _same_bytes(
        _step_lookup(event_ts, event_vals, query_ts),
        _reference_step_lookup(event_ts, event_vals, query_ts),
    )


@pytest.mark.parametrize(
    "query",
    [
        param(0.0, id="before_first_event"),
        param(2.5, id="between_events"),
    ],
)  # fmt: skip
def test_step_lookup_scalar_query_matches_reference_bytes(query: float) -> None:
    event_ts = np.array([1.0, 2.0, 3.0])
    event_vals = np.array([1.5, -2.25, 4.0])
    query_ts = np.float64(query)
    assert _same_bytes(
        np.asarray(_step_lookup(event_ts, event_vals, query_ts)),
        np.asarray(_reference_step_lookup(event_ts, event_vals, query_ts)),
    )


def test_segment_stats_random_segments_match_reference_percentiles() -> None:
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 300))
        val = rng.choice([0.0, -0.0, 0.5, 7.0, 1e-12], n) * rng.random(n)
        dur = rng.integers(1, 1000, n).astype(np.float64)
        stats = _segment_stats(val.copy(), dur.copy(), float(dur.sum()))
        got = [stats.p50, stats.p90, stats.p95, stats.p99]
        ref = _reference_percentiles(val, dur)
        assert np.array(got).tobytes() == np.array(ref).tobytes(), f"seed {seed}"
