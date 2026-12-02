# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from aiperf.common.finite import is_finite_value
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models import ProfileResults
from aiperf.exporters.aggregate.aggregate_base_exporter import (
    FINAL_CONFIG_MISMATCH_REASON,
    FINAL_CONFIG_UNVERIFIED_REASON,
    compute_submission_outcome,
    runtime_response_counts,
)
from aiperf.exporters.exporter_config import ExporterConfig


class ConsoleSubmissionExporter(AIPerfLoggerMixin):
    """Show whether a scenario run is a valid submission.

    Prints the same verdict that ``profile_export_aiperf.json`` records as
    ``metadata.submission_valid``, with its reasons. When the scenario
    requires it, the run's final-config hash is compared with the official
    one carried by the config. No-op for runs without a scenario.
    """

    def __init__(self, exporter_config: ExporterConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        self._results = exporter_config.results
        self._cfg = exporter_config.cfg
        self._run = exporter_config.run

    async def export(self, console: Console) -> None:
        scenario_name = getattr(self._cfg, "scenario", None)
        resolved = getattr(self._run, "resolved", None)
        outcome = getattr(resolved, "scenario_outcome", None)
        if scenario_name is None or outcome is None or self._results is None:
            return

        from aiperf.common.scenario import get_scenario

        total_responses, context_overflow_count, error_count = _response_counts(
            self._results
        )
        valid, reasons = compute_submission_outcome(
            scenario_name=scenario_name,
            validator_submission_valid=outcome.submission_valid,
            validator_reasons=list(outcome.submission_invalid_reasons),
            total_responses=total_responses,
            context_overflow_count=context_overflow_count,
            was_cancelled=bool(self._results.was_cancelled),
            require_final_config_match=get_scenario(
                scenario_name
            ).require_final_config_match,
            final_config_match=getattr(resolved, "final_config_match", None),
            error_count=error_count,
            unfinished_slices=self._results.unfinished_slices,
        )

        console.print()
        console.print(
            Panel(
                self._body(bool(valid), reasons),
                title=f"Submission check ({scenario_name})",
                border_style="bold green" if valid else "bold red",
                title_align="center",
                padding=(0, 2),
                expand=False,
            )
        )
        console.file.flush()

    def _body(self, valid: bool, reasons: list[str]) -> Text:
        sha256 = getattr(self._run.resolved, "final_config_sha256", None)
        expected = getattr(self._cfg, "expected_final_config_sha256", None)
        text = Text()
        if valid:
            text.append("Valid submission", style="bold green")
        else:
            text.append("Not a submission", style="bold red")
            text.append(f": {', '.join(reasons)}")
        text.append(f"\nFinal config sha256: {sha256}")
        text.append(f"\nOfficial sha256:     {expected or 'not set in the config'}")
        if FINAL_CONFIG_MISMATCH_REASON in reasons:
            text.append(
                "\nThe run differs from the official config. Compare "
                f"{self._run.artifact_dir / 'final_config.yaml'} with the output of "
                "'aiperf config hash <official config> -o reference.yaml'."
            )
        elif FINAL_CONFIG_UNVERIFIED_REASON in reasons:
            text.append(
                "\nRun the official submission config, which carries "
                "expectedFinalConfigSha256."
            )
        outcome = getattr(self._run.resolved, "scenario_outcome", None)
        violations = getattr(outcome, "violations", None) or []
        if violations:
            text.append(
                "\nSettings that break the scenario rules: "
                + ", ".join(v.flag for v in violations)
            )
        return text


def _response_counts(results: ProfileResults) -> tuple[int, int, int]:
    """Return (total, overflows, other errors) as the JSON export counts them."""

    def avg(tag: str) -> int:
        metric = results.get(tag)
        if metric is None or not is_finite_value(metric.avg):
            return 0
        return int(metric.avg)

    return runtime_response_counts(
        request_count=avg("request_count"),
        error_request_count=avg("error_request_count"),
        skipped_overflow_count=int(results.context_overflow_count or 0),
        overflow_count=avg("context_overflow_count")
        + int(results.context_overflow_count or 0),
    )
