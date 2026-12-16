# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest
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
    skipped_s: float = 0.0,
    serving: list[str] | None = None,
) -> RunPower:
    """The power of a run that did 100 tokens/s over an hour of measuring, plus ``skipped_s``."""
    file = tmp_path / "gpu_telemetry_export.jsonl"
    file.write_bytes(b"\n".join(line for gpu in lines for line in gpu))
    window = MeasuringWindow(start_ns=WINDOW_S[0] * S, end_ns=WINDOW_S[1] * S, ended_by="time")  # fmt: skip
    throughput = WindowThroughput(
        tokens_per_second=100,
        input_tokens=0,
        output_tokens=0,
        window_s=3_600,
        idle_skipped_s=skipped_s,
        requests=1,
    )
    return run_power(
        file,
        LoopRun(lanes=1, window=window),
        throughput,
        first_request_ns=FIRST_REQUEST_S * S,
        serving_gpus=["GPU-a"] if serving is None else serving,
    )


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


def test_run_power_counts_only_the_gpus_named_on_every_node(tmp_path: Path) -> None:
    power = power_of(
        tmp_path,
        served("GPU-a", hostname="node1"),
        served("GPU-idle", busy=200, hostname="node1"),
        served("GPU-b", busy=700, hostname="node2"),
        serving=["GPU-a", "GPU-b"],
    )

    assert power.gpus_named
    assert [(gpu.hostname, gpu.window_w) for gpu in power.gpus] == [("node1", 800), ("node2", 700)]  # fmt: skip
    assert power.mean_power_w == 1_500
    assert power.gpus_left_out == ["GPU-idle"]


def test_run_power_none_named_gives_no_figure_and_lists_them(tmp_path: Path) -> None:
    power = power_of(tmp_path, served("GPU-a"), served("GPU-idle", busy=200), serving=[])  # fmt: skip

    assert not power.gpus_named
    assert power.tokens_per_second_per_megawatt is power.window_power_w is None
    assert "--serving-gpus" in power.no_figure_because
    assert {gpu.gpu_uuid: gpu.window_w for gpu in power.gpus} == {"GPU-a": 800, "GPU-idle": 200}  # fmt: skip


@pytest.mark.parametrize(
    "lines",
    [[], [reading(at, "GPU-b", None) for at in range(940, 5_600, 30)]],
    ids=["never-read", "reports-no-power"],
)
def test_run_power_serving_gpu_with_no_reading_is_named(
    tmp_path: Path, lines: list[bytes]
) -> None:
    power = power_of(tmp_path, served("GPU-a"), lines, serving=["GPU-a", "GPU-b"])

    assert power.gpus_without_readings == ["GPU-b"]
    assert power.tokens_per_second_per_megawatt is None
    assert "GPU-b" in power.no_figure_because


def test_run_power_skipped_pauses_draw_idle_power(tmp_path: Path) -> None:
    power = power_of(tmp_path, served("GPU-a"), skipped_s=10_800)

    assert power.idle_power_w == 200
    # 1 h at 800 W and 3 h at 200 W, over the 4 h that the throughput counts.
    assert power.energy_j == approx(3_600 * 800 + 10_800 * 200)
    assert power.mean_power_w == approx(350)
    assert power.tokens_per_second_per_megawatt == approx(100 / 350e-6)


def test_run_power_skipped_pauses_and_no_idle_reading_gives_no_figure(
    tmp_path: Path,
) -> None:
    from_the_start = [
        line
        for line in served("GPU-a")
        if orjson.loads(line)["timestamp_ns"] >= 990 * S
    ]

    power = power_of(tmp_path, from_the_start, skipped_s=10_800)

    assert power.window_power_w == 800
    assert power.idle_power_w is None
    assert power.tokens_per_second_per_megawatt is None
    assert "idle power was not read" in power.no_figure_because


def test_run_power_one_old_reading_is_no_idle_power(tmp_path: Path) -> None:
    # The node is read at two addresses, so the one reading is there twice.
    one = [reading(950, "GPU-a", 200), reading(950.1, "GPU-a", 200, "http://localhost:9400/metrics")]  # fmt: skip
    measured = [reading(at, "GPU-a", 800) for at in range(1_000, 5_600, 30)]

    power = power_of(tmp_path, one, measured, skipped_s=10_800)

    assert power.idle_power_w is None
    assert power.tokens_per_second_per_megawatt is None


def test_run_power_a_second_skipped_needs_no_idle_reading(tmp_path: Path) -> None:
    measured = [reading(at, "GPU-a", 800) for at in range(1_000, 5_600, 30)]

    power = power_of(tmp_path, measured, skipped_s=1)

    assert power.idle_power_w is None
    assert power.mean_power_w == approx(800)


def test_run_power_measuring_never_started_has_none() -> None:
    assert run_power(None, LoopRun(lanes=1), None) is None
