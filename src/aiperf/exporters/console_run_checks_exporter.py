# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Any

from rich.console import Console
from rich.table import Table

from aiperf.common.enums import RunCheckStatus
from aiperf.common.exceptions import ConsoleExporterDisabled
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.exporters.exporter_config import ExporterConfig

STATUS_STYLES = {
    RunCheckStatus.OK: "green",
    RunCheckStatus.WARN: "bold yellow",
    RunCheckStatus.FAIL: "bold red",
    RunCheckStatus.UNAVAILABLE: "dim",
}


class ConsoleRunChecksExporter(AIPerfLoggerMixin):
    """Prints the end-of-run checks, and names the failed ones that make the run an invalid submission."""

    def __init__(self, exporter_config: ExporterConfig, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        results = exporter_config.results
        run_checks = results.run_checks if results is not None else None
        if not run_checks:
            raise ConsoleExporterDisabled("The scenario runs no checks.")
        self.run_checks = run_checks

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
        failed = [
            check.name
            for check in self.run_checks
            if check.status == RunCheckStatus.FAIL
        ]
        if failed:
            console.print(
                f"[bold red]Not a valid submission: {', '.join(failed)} failed. "
                "The results are written, with submission_valid false.[/bold red]"
            )
        console.file.flush()
