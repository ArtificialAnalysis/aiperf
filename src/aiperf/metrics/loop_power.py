# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Power of the GPUs over the measuring window, worked out from gpu_telemetry_export.jsonl."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import orjson

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import WindowThroughput
from aiperf.common.models.run_power_models import GpuPower, RunPower
from aiperf.gpu_telemetry.constants import AMD_POWER_FIELD, NVIDIA_POWER_USAGE_FIELD
from aiperf.gpu_telemetry.idle_power import IDLE_READ_SECONDS, enough_idle_readings

LONGEST_GAP_SECONDS = 180
"""A GPU with no reading for longer than this inside the window was not read all through it. A shorter gap, as when an
exporter restarts, hardly moves a mean over an hour: 0.2% on average on real runs, and 2.2% at the very worst."""
LITTLE_SKIPPED = 0.01
"""Skipped time up to this share of the window needs no idle reading: it counts at the window's power, which moves the
mean by under 1%. From 16 users a run skips a second or two."""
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


def _idle_power(
    readings: list[tuple[int, float]], first_request_ns: int | None
) -> float | None:
    """Mean power in the last minute before anything was sent. None when too few readings show it."""
    if first_request_ns is None:
        return None
    before = [at_ns for at_ns, _ in readings if at_ns < first_request_ns]
    if not before or not enough_idle_readings(before[0], before[-1], first_request_ns):
        return None
    idle_ns = IDLE_READ_SECONDS * NANOS_PER_SECOND
    return mean_power(readings, first_request_ns - idle_ns, first_request_ns)[0]


def _gpu_power(
    uuid: str, gpu: _Readings, window: MeasuringWindow, first_request_ns: int | None
) -> GpuPower:
    window_w, gap_s = mean_power(gpu.readings, window.start_ns, window.end_ns)
    return GpuPower(
        gpu_uuid=uuid,
        hostname=gpu.hostname,
        gpu_index=gpu.gpu_index,
        gpu_model_name=gpu.gpu_model_name,
        window_w=window_w,
        idle_w=_idle_power(gpu.readings, first_request_ns),
        longest_gap_s=gap_s,
    )


def _all_of(watts: Iterable[float | None]) -> float | None:
    """The sum, or None when one of them is not known."""
    watts = list(watts)
    return None if not watts or None in watts else sum(watts)


def run_power(
    telemetry_file: Path | None,
    loop_run: LoopRun | None,
    throughput: WindowThroughput | None,
    *,
    first_request_ns: int | None = None,
    serving_gpus: Collection[str] = (),
) -> RunPower | None:
    """The run's power and its throughput per megawatt. None when measuring never started.

    ``first_request_ns`` is when the run sent its first request: the readings before it are of idle GPUs.
    ``serving_gpus`` are the UUIDs the run named with --serving-gpus. With none named there is no figure: idle GPUs among
    the ones that were read would make it too low, and a node that was not read too high.

    Nothing in the power file may leave the run's other figures ungraded: a fault here is the reason there is no figure.
    """
    try:
        return _run_power(
            telemetry_file,
            loop_run,
            throughput,
            first_request_ns=first_request_ns,
            serving_gpus=serving_gpus,
        )
    except Exception as e:  # noqa: BLE001 - see above
        return RunPower(
            gpus_named=bool(serving_gpus),
            gpus_without_readings=list(serving_gpus),
            no_figure_because=f"The power could not be worked out: {e!r}.",
        )


def _run_power(
    telemetry_file: Path | None,
    loop_run: LoopRun | None,
    throughput: WindowThroughput | None,
    *,
    first_request_ns: int | None,
    serving_gpus: Collection[str],
) -> RunPower | None:
    if loop_run is None or loop_run.window is None or throughput is None:
        return None
    read = read_power(telemetry_file) if telemetry_file else {}
    if not read:
        return RunPower(
            gpus_named=bool(serving_gpus),
            gpus_without_readings=list(serving_gpus),
            no_figure_because=f"No GPU power was read: there is no {telemetry_file.name}."
            if telemetry_file and not telemetry_file.is_file()
            else "No GPU power was read.",
        )
    gpus = [
        _gpu_power(uuid, gpu, loop_run.window, first_request_ns)
        for uuid, gpu in read.items()
        if not serving_gpus or uuid in serving_gpus
    ]
    gpus.sort(key=lambda gpu: (gpu.hostname or "", gpu.gpu_index))
    unread = [uuid for uuid in serving_gpus if uuid not in read]
    unread += [
        gpu.gpu_uuid
        for gpu in gpus
        if gpu.window_w is None or gpu.longest_gap_s > LONGEST_GAP_SECONDS
    ]
    known = bool(serving_gpus) and not unread
    power = RunPower(
        window_power_w=_all_of(gpu.window_w for gpu in gpus) if known else None,
        idle_power_w=_all_of(gpu.idle_w for gpu in gpus) if known else None,
        gpus_named=bool(serving_gpus),
        gpus=gpus,
        gpus_left_out=sorted(read.keys() - {gpu.gpu_uuid for gpu in gpus}),
        gpus_without_readings=unread,
    )
    return _with_figures(power, throughput)


def _with_figures(power: RunPower, throughput: WindowThroughput) -> RunPower:
    """``power`` with its energy, its mean over the throughput's own time, and throughput per megawatt."""
    skipped_s = throughput.idle_skipped_s
    idle_w = power.idle_power_w
    if idle_w is None and skipped_s <= LITTLE_SKIPPED * throughput.window_s:
        idle_w = power.window_power_w
    why_not = None
    if not power.gpus_named:
        why_not = "The run did not name the GPUs that serve the model. Name them with --serving-gpus, which `aiperf grade` takes too."
    elif power.gpus_without_readings:
        why_not = f"These GPUs gave no power reading for over {LONGEST_GAP_SECONDS // 60} minutes of the measuring window: {', '.join(power.gpus_without_readings)}."
    elif idle_w is None:
        why_not = f"The run skipped {skipped_s:,.0f} s of pauses, and the GPUs' idle power was not read before its first request."
    if why_not is not None:
        return power.model_copy(update={"no_figure_because": why_not})
    energy_j = power.window_power_w * throughput.window_s + idle_w * skipped_s
    seconds = throughput.window_s + skipped_s
    mean_w = energy_j / seconds if seconds else None
    rate = throughput.tokens_per_second
    return power.model_copy(
        update={
            "energy_j": energy_j,
            "mean_power_w": mean_w,
            "tokens_per_second_per_megawatt": rate * WATTS_PER_MEGAWATT / mean_w
            if mean_w and rate is not None
            else None,
        }
    )
