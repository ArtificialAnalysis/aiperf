# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Any

from rich.console import Console
from rich.table import Table

from aiperf.common.changed_settings import changed_settings, changed_settings_line
from aiperf.common.enums import RunCheckStatus
from aiperf.common.exceptions import ConsoleExporterDisabled
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models.run_check_models import RunCheck
from aiperf.common.scenario.registry import SCENARIOS
from aiperf.exporters.exporter_config import ExporterConfig

STATUS_STYLES = {
    RunCheckStatus.OK: "green",
    RunCheckStatus.WARN: "bold yellow",
    RunCheckStatus.FAIL: "bold red",
    # A field the server left out is a flag, like a warning.
    RunCheckStatus.NOT_REPORTED: "bold yellow",
    RunCheckStatus.NOT_APPLICABLE: "dim",
}


def _status_cell(check: RunCheck) -> str:
    style = STATUS_STYLES[check.status]
    return f"[{style}]{check.status.replace('_', ' ').upper()}[/{style}]"


def _slice_requests_cell(check: RunCheck, twin: RunCheck | None) -> str:
    """The same check's status on slice requests alone, with its value where the status differs from the verdict's."""
    if twin is None:
        return ""
    if twin.status == check.status or twin.value is None:
        return _status_cell(twin)
    return f"{_status_cell(twin)} ({twin.value:.3g})"


class ConsoleRunChecksExporter(AIPerfLoggerMixin):
    """Prints the end-of-run checks."""

    def __init__(self, exporter_config: ExporterConfig, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        run_checks = getattr(exporter_config.results, "run_checks", None)
        if not run_checks:
            raise ConsoleExporterDisabled("The scenario runs no checks.")
        self.run_checks = run_checks
        self.slice_requests = {
            check.name: check
            for check in getattr(
                exporter_config.results, "run_checks_slice_requests", None
            )
            or []
        }
        self.measuring_start_s = getattr(
            exporter_config.results, "measuring_start_s", None
        )
        self.run_stop = getattr(exporter_config.results, "run_stop", None)
        self.pooled_speed = getattr(exporter_config.results, "pooled_speed", None)
        self.window_throughput = getattr(
            exporter_config.results, "window_throughput", None
        )
        self.first_token_waits = getattr(
            exporter_config.results, "first_token_waits", None
        )
        self.server_silence = getattr(exporter_config.results, "server_silence", None)
        self.scenario = SCENARIOS.get(getattr(exporter_config.cfg, "scenario", None))

    async def export(self, console: Console) -> None:
        console.print()
        console.print(self._checks_table())
        for line in self._figures():
            console.print(line)
        if changed := changed_settings_line(changed_settings(scenario=self.scenario)):
            # A value may hold square brackets, which are not markup.
            console.print(changed, markup=False)
        if self.run_stop is not None:
            console.print(
                f"[bold red]The run was stopped early ({self.run_stop.reason}), which makes it invalid: "
                f"{self.run_stop.detail}[/bold red]"
            )
        if any(check.status == RunCheckStatus.FAIL for check in self.run_checks):
            console.print("[bold red]A failed check makes this run invalid.[/bold red]")
        console.file.flush()

    def _checks_table(self) -> Table:
        table = Table(title="Run Checks")
        table.add_column("Check", style="cyan", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        if self.slice_requests:
            # The same check on each user's measured requests alone; not part of the verdict.
            table.add_column("Slice requests", no_wrap=True)
        table.add_column("Result")
        table.add_column("Limits", style="dim")
        for check in self.run_checks:
            cells = [check.name, _status_cell(check)]
            if self.slice_requests:
                cells.append(
                    _slice_requests_cell(check, self.slice_requests.get(check.name))
                )
            table.add_row(*cells, check.detail, check.limits)
        return table

    def _figures(self) -> list[str]:
        """The run's published figures, one line each, for those it has."""
        lines = []
        if self.measuring_start_s is not None:
            lines.append(
                f"Measuring started at minute {self.measuring_start_s / 60:.1f}."
            )
        waits = self.first_token_waits
        if waits is not None and waits.longest_s is not None:
            lines.append(
                f"Longest wait for a first token: {waits.longest_s:,.1f} s, the requests up to each user's first "
                "reply included."
            )
        speed = self.pooled_speed
        counts = [
            ("slice requests", speed and speed.slice_requests),
            ("all traffic", speed and speed.all_traffic),
        ]
        speeds = ", ".join(
            f"{count.tokens_per_second:,.1f} tokens/s on {name}"
            for name, count in counts
            if count and count.tokens_per_second is not None
        )
        if speeds:
            lines.append(f"Pooled speed: {speeds}.")
        throughput = self.window_throughput
        if throughput is not None and throughput.tokens_per_second is not None:
            lines.append(
                f"Throughput: {throughput.tokens_per_second:,.0f} tokens/s on all traffic over the measuring "
                f"window ({throughput.input_tokens:,.0f} input and {throughput.output_tokens:,.0f} output tokens "
                f"in {throughput.window_s + throughput.idle_skipped_s:,.0f} s)."
            )
        silence = self.server_silence
        if silence is not None and silence.longest_from_s is not None:
            lines.append(
                f"Longest time with requests in flight and nothing arriving: {silence.longest_s:,.1f} s, from "
                f"{silence.longest_from_s:,.0f} s into measuring, with up to {silence.requests_in_flight:,} in flight. "
                "Reported, not graded."
            )
        return lines
