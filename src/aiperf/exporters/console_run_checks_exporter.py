# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Any

from rich.console import Console
from rich.table import Table

from aiperf.common.changed_settings import changed_settings, changed_settings_line
from aiperf.common.enums import RunCheckStatus
from aiperf.common.exceptions import ConsoleExporterDisabled
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.scenario.registry import SCENARIOS
from aiperf.exporters.exporter_config import ExporterConfig

STATUS_STYLES = {
    RunCheckStatus.OK: "green",
    RunCheckStatus.WARN: "bold yellow",
    RunCheckStatus.FAIL: "bold red",
    RunCheckStatus.UNAVAILABLE: "dim",
}


class ConsoleRunChecksExporter(AIPerfLoggerMixin):
    """Prints the end-of-run checks."""

    def __init__(self, exporter_config: ExporterConfig, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        run_checks = getattr(exporter_config.results, "run_checks", None)
        if not run_checks:
            raise ConsoleExporterDisabled("The scenario runs no checks.")
        self.run_checks = run_checks
        self.measuring_start_s = getattr(
            exporter_config.results, "measuring_start_s", None
        )
        self.run_stop = getattr(exporter_config.results, "run_stop", None)
        self.was_cancelled = getattr(exporter_config.results, "was_cancelled", False)
        self.loop_run = getattr(exporter_config.results, "loop_run", None)
        self.scenario = SCENARIOS.get(getattr(exporter_config.cfg, "scenario", None))

    async def export(self, console: Console) -> None:
        table = Table(title="Run Checks")
        table.add_column("Check", style="cyan", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Result")
        table.add_column("Limits", style="dim")
        for check in self.run_checks:
            style = STATUS_STYLES[check.status]
            table.add_row(
                check.name,
                f"[{style}]{check.status.upper()}[/{style}]",
                check.detail,
                check.limits,
            )
        console.print()
        console.print(table)
        if self.measuring_start_s is not None:
            console.print(
                f"Measuring started at minute {self.measuring_start_s / 60:.1f}."
            )
        if changed := changed_settings_line(changed_settings(scenario=self.scenario)):
            # A value may hold square brackets, which are not markup.
            console.print(changed, markup=False)
        for line in self._why_it_ended_early():
            console.print(f"[bold red]{line}[/bold red]")
        if any(check.status == RunCheckStatus.FAIL for check in self.run_checks):
            console.print("[bold red]A failed check makes this run invalid.[/bold red]")
        console.file.flush()

    def _why_it_ended_early(self) -> list[str]:
        """What ended the run before its end, for one that was stopped or interrupted, and whether it had measured."""
        if self.run_stop is not None:
            lines = [f"The run was stopped early ({self.run_stop.reason}), which makes it invalid: {self.run_stop.detail}"]  # fmt: skip
        elif self.was_cancelled:
            lines = ["The run was interrupted, which makes it invalid."]
        else:
            return []
        if self.loop_run is not None and self.loop_run.window is None:
            lines.append("Measuring had not started, so there is no speed.")
        return lines
