# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Power of the GPUs over the measuring window, worked out from gpu_telemetry_export.jsonl."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import orjson

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import WindowThroughput
from aiperf.common.models.run_power_models import GpuPower, RunPower
from aiperf.gpu_telemetry.constants import AMD_POWER_FIELD, NVIDIA_POWER_USAGE_FIELD

WATTS_PER_MEGAWATT = 1_000_000


@dataclass(slots=True)
class _Readings:
    """One GPU's power readings, from every address it was read at."""

    gpu_index: int
    gpu_model_name: str
    hostname: str | None
    readings: list[tuple[int, float]] = field(default_factory=list)


def read_power(telemetry_file: Path) -> dict[str, _Readings]:
    """Each GPU's power readings in time order, by UUID: a GPU read at two addresses is one GPU.

    A line that cannot be read, such as a last one cut short, is left out: it must not cost the run its other figures.
    """
    gpus: dict[str, _Readings] = {}
    if not telemetry_file.is_file():
        return gpus
    with telemetry_file.open("rb") as lines:
        for line in lines:
            try:
                row = orjson.loads(line)
                data = row["telemetry_data"]
                watts = data.get(NVIDIA_POWER_USAGE_FIELD)
                if watts is None:
                    watts = data.get(AMD_POWER_FIELD)
                # A GPU draws some power even when idle, so 0 W is no reading.
                if not isinstance(watts, int | float) or watts <= 0:
                    continue
                reading = (row["timestamp_ns"], watts)
                gpu = gpus.setdefault(
                    row["gpu_uuid"],
                    _Readings(
                        gpu_index=row["gpu_index"],
                        gpu_model_name=row["gpu_model_name"],
                        hostname=row.get("hostname"),
                    ),
                )
            except (orjson.JSONDecodeError, KeyError, TypeError):
                continue
            gpu.readings.append(reading)
    for gpu in gpus.values():
        gpu.readings.sort()
    return gpus


def mean_power(
    readings: list[tuple[int, float]], start_ns: int, end_ns: int
) -> tuple[float | None, float]:
    """Mean power between two times, and the longest part of that time with no new reading, in seconds.

    A reading holds until the next one. The last reading before ``start_ns`` opens the time, and what passed before
    ``start_ns`` is in neither figure. The mean is None with no reading to hold.
    """
    held: list[tuple[int, float]] = []
    for at_ns, watts in readings:
        if at_ns >= end_ns:
            break
        if at_ns <= start_ns:
            held = [(at_ns, watts)]
        else:
            held.append((at_ns, watts))
    if not held:
        return None, (end_ns - start_ns) / NANOS_PER_SECOND
    ends = [at_ns for at_ns, _ in held[1:]] + [end_ns]
    lasted_ns = [
        until_ns - max(at_ns, start_ns)
        for (at_ns, _), until_ns in zip(held, ends, strict=True)
    ]
    watts_ns = sum(
        watts * lasted for (_, watts), lasted in zip(held, lasted_ns, strict=True)
    )
    # With no reading before the time, the part up to the first one is a gap too.
    gap_ns = max(held[0][0] - start_ns, *lasted_ns)
    whole_ns = sum(lasted_ns)
    return watts_ns / whole_ns if whole_ns else None, gap_ns / NANOS_PER_SECOND


def _gpu_power(uuid: str, gpu: _Readings, window: MeasuringWindow) -> GpuPower:
    window_w, gap_s = mean_power(gpu.readings, window.start_ns, window.end_ns)
    return GpuPower(
        gpu_uuid=uuid,
        hostname=gpu.hostname,
        gpu_index=gpu.gpu_index,
        gpu_model_name=gpu.gpu_model_name,
        window_w=window_w,
        longest_gap_s=gap_s,
    )


def run_power(
    telemetry_file: Path | None,
    loop_run: LoopRun | None,
    throughput: WindowThroughput | None,
) -> RunPower | None:
    """The run's power and its throughput per megawatt. None when measuring never started, or no power was read.

    Power is no part of the verdict, so nothing in its file may leave the run ungraded: a fault here is the reason there
    is no figure.
    """
    try:
        return _run_power(telemetry_file, loop_run, throughput)
    except Exception as e:  # noqa: BLE001 - see above
        return RunPower(no_figure_because=f"The power could not be worked out: {e!r}.")


def _run_power(
    telemetry_file: Path | None,
    loop_run: LoopRun | None,
    throughput: WindowThroughput | None,
) -> RunPower | None:
    if loop_run is None or loop_run.window is None or throughput is None:
        return None
    read = read_power(telemetry_file) if telemetry_file else {}
    if not read:
        return None
    gpus = [_gpu_power(uuid, gpu, loop_run.window) for uuid, gpu in read.items()]
    gpus.sort(key=lambda gpu: (gpu.hostname or "", gpu.gpu_index))
    watts = [gpu.window_w for gpu in gpus]
    mean_w = None if None in watts else sum(watts)
    rate = throughput.tokens_per_second
    return RunPower(
        tokens_per_second_per_megawatt=rate * WATTS_PER_MEGAWATT / mean_w
        if mean_w and rate is not None
        else None,
        mean_power_w=mean_w,
        no_figure_because="A GPU gave no power reading in the measuring window."
        if mean_w is None
        else None,
        gpus=gpus,
    )
