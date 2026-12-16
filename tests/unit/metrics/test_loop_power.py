# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
from pytest import approx

from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import WindowThroughput
from aiperf.common.models.run_power_models import RunPower
from aiperf.metrics.loop_power import mean_power, run_power

S = 1_000_000_000
FIRST_REQUEST_S = 1_000
WINDOW_S = (2_000, 5_600)


def reading(at_s: float, gpu: str, watts: float | None, url: str = "http://a:9400/metrics", **row: object) -> bytes:  # fmt: skip
    return orjson.dumps(
        {
            "timestamp_ns": round(at_s * S),
            "telemetry_source_url": url,
            "gpu_index": 0,
            "gpu_uuid": gpu,
            "gpu_model_name": "B300",
            "telemetry_data": {} if watts is None else {"nvidia_power_usage": watts},
        }
        | row
    )


def served(gpu: str, *, idle: float = 200, busy: float = 800, **row: object) -> list[bytes]:  # fmt: skip
    """A GPU that idles before the run and draws the same all through it, read every 30 s."""
    return [
        reading(at, gpu, idle if at < FIRST_REQUEST_S else busy, **row)
        for at in range(FIRST_REQUEST_S - 60, WINDOW_S[1] + 60, 30)
    ]


def power_of(
    tmp_path: Path,
    *lines: list[bytes],
) -> RunPower:
    """The power of a run that did 100 tokens/s over an hour of measuring."""
    file = tmp_path / "gpu_telemetry_export.jsonl"
    file.write_bytes(b"\n".join(line for gpu in lines for line in gpu))
    window = MeasuringWindow(start_ns=WINDOW_S[0] * S, end_ns=WINDOW_S[1] * S, ended_by="time")  # fmt: skip
    throughput = WindowThroughput(
        tokens_per_second=100,
        input_tokens=0,
        output_tokens=0,
        window_s=3_600,
        idle_skipped_s=0,
        requests=1,
    )
    return run_power(file, LoopRun(lanes=1, window=window), throughput)


def test_mean_power_holds_each_reading_until_the_next() -> None:
    readings = [(0, 100.0), (10 * S, 400.0), (30 * S, 200.0)]

    mean, gap_s = mean_power(readings, 5 * S, 40 * S)

    # 5 s at 100 W, 20 s at 400 W, 10 s at 200 W.
    assert mean == approx((500 + 8_000 + 2_000) / 35)
    assert gap_s == 20


def test_mean_power_time_before_the_start_is_no_gap() -> None:
    readings = [(0, 100.0), (185 * S, 100.0), (195 * S, 100.0)]

    _, gap_s = mean_power(readings, 170 * S, 200 * S)

    assert gap_s == 15


def test_mean_power_first_reading_after_the_start_leaves_a_gap() -> None:
    mean, gap_s = mean_power([(30 * S, 100.0)], 0, 40 * S)

    assert (mean, gap_s) == (100.0, 30)


def test_mean_power_no_reading_by_the_end_is_not_known() -> None:
    mean, gap_s = mean_power([(50 * S, 100.0)], 0, 40 * S)

    assert (mean, gap_s) == (None, 40)


def test_run_power_is_over_the_window_and_not_the_start(tmp_path: Path) -> None:
    start_up = [reading(at, "GPU-a", 900) for at in range(1_000, 2_000, 30)]
    measured = [reading(at, "GPU-a", 600) for at in range(2_000, 5_600, 30)]

    power = power_of(tmp_path, start_up, measured)

    assert power.mean_power_w == 600
    assert power.tokens_per_second_per_megawatt == approx(100 / 600e-6)


def test_run_power_damaged_line_costs_only_itself(tmp_path: Path) -> None:
    whole = served("GPU-a")
    no_index = orjson.dumps({k: v for k, v in orjson.loads(whole[0]).items() if k != "gpu_index"})  # fmt: skip

    power = power_of(tmp_path, [no_index, *whole, whole[-1][:40], b"[]", b"{}"])

    assert power.mean_power_w == 800


def test_run_power_gpu_read_at_two_addresses_counts_once(tmp_path: Path) -> None:
    power = power_of(
        tmp_path,
        served("GPU-a"),
        served("GPU-a", url="http://localhost:9400/metrics"),
    )

    assert [gpu.gpu_uuid for gpu in power.gpus] == ["GPU-a"]
    assert power.mean_power_w == 800


def test_run_power_measuring_never_started_has_none() -> None:
    assert run_power(None, LoopRun(lanes=1), None) is None
