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


class ConsoleRunChecksExporter(AIPerfLoggerMixin):
    """Prints the end-of-run checks."""

    def __init__(self, exporter_config: ExporterConfig, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        run_checks = getattr(exporter_config.results, "run_checks", None)
        if not run_checks:
            raise ConsoleExporterDisabled("The scenario runs no checks.")
        self.run_checks = run_checks
        self.request_figures = getattr(exporter_config.results, "request_figures", None)
        self.measuring_start_s = getattr(
            exporter_config.results, "measuring_start_s", None
        )
        self.run_stop = getattr(exporter_config.results, "run_stop", None)
        self.was_cancelled = getattr(exporter_config.results, "was_cancelled", False)
        self.loop_run = getattr(exporter_config.results, "loop_run", None)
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

    def _checks_table(self) -> Table:
        table = Table(title="Run Checks")
        table.add_column("Check", style="cyan", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Result")
        table.add_column("Limits", style="dim")
        for check in self.run_checks:
            table.add_row(check.name, _status_cell(check), check.detail, check.limits)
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
        speed = self.pooled_speed and self.pooled_speed.all_traffic
        if speed and speed.tokens_per_second is not None:
            lines.append(
                f"Pooled speed: {speed.tokens_per_second:,.1f} tokens/s on all traffic."
            )
        figures = self.request_figures
        if figures and figures.time_to_first_token_s and figures.output_speed:
            ttft, output = figures.time_to_first_token_s, figures.output_speed
            lines.append(
                f"On the same {figures.requests:,} requests: time to first token {ttft.p50:,.2f} s at the median and "
                f"{ttft.p90:,.2f} s at the 90th percentile; output speed {output.p50:,.1f} tokens/s at the median. The "
                "tables above count each user's measured requests only."
            )
        throughput = self.window_throughput
        if throughput is not None and throughput.tokens_per_second is not None:
            lines.append(
                f"Throughput: {throughput.tokens_per_second:,.0f} tokens/s on all traffic over the measuring "
                f"window ({throughput.input_tokens:,.0f} input and {throughput.output_tokens:,.0f} output tokens "
                f"in {throughput.window_s + throughput.idle_skipped_s:,.0f} s)."
            )
        power = throughput and throughput.power
        if power is not None and power.tokens_per_second_per_megawatt is not None:
            lines.append(
                f"Throughput per megawatt: {power.tokens_per_second_per_megawatt:,.0f} tokens/s, at a mean of "
                f"{power.mean_power_w:,.0f} W over {len(power.gpus)} GPUs named as serving."
            )
        elif power is not None and power.no_figure_because:
            lines.append(f"No throughput per megawatt. {power.no_figure_because}")
        silence = self.server_silence
        if silence is not None and silence.longest_from_s is not None:
            lines.append(
                f"Longest time with requests in flight and nothing arriving: {silence.longest_s:,.1f} s, from "
                f"{silence.longest_from_s:,.0f} s into measuring, with up to {silence.requests_in_flight:,} in flight. "
                "Reported, not graded."
            )
        return lines
