# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections import deque

from aiperf.common.scenario.base import DeadServerStop


class DeadServerWatch:
    """Counts requests as they end, to tell a dead server from one that fails now and then."""

    def __init__(self, rules: DeadServerStop, users: int) -> None:
        self.rules = rules
        self.in_a_row_limit = max(
            rules.failures_in_a_row, rules.failures_in_a_row_per_user * users
        )
        self.span_min_requests = max(
            rules.span_min_requests, rules.span_min_requests_per_user * users
        )
        self.in_a_row = 0
        self.in_a_row_since = 0.0
        # When the span's failed share last went over its limit, if it is still over.
        self.over_share_since: float | None = None
        # (end time in seconds, failed) for each request that ended inside the span
        self.span: deque[tuple[float, bool]] = deque()
        self.span_failures = 0

    def observe(self, failed: bool, at_s: float) -> str | None:
        """Count one ended request. Returns what was seen once the server counts as dead, else None."""
        rules = self.rules
        if failed and not self.in_a_row:
            self.in_a_row_since = at_s
        self.in_a_row = self.in_a_row + 1 if failed else 0
        self.span.append((at_s, failed))
        self.span_failures += failed
        while self.span[0][0] < at_s - rules.span_seconds:
            self.span_failures -= self.span.popleft()[1]

        ended = len(self.span)
        over_share = (
            ended >= self.span_min_requests
            and self.span_failures > rules.span_failed_share * ended
        )
        if not over_share:
            self.over_share_since = None
        elif self.over_share_since is None:
            self.over_share_since = at_s
        # Only a failure can show a dead server: a reply that arrives while the span still holds an earlier burst
        # of failures, as at the start of a run, is the server answering.
        if not failed:
            return None
        failing_for_s = at_s - self.in_a_row_since
        if (
            self.in_a_row > self.in_a_row_limit
            and failing_for_s >= rules.min_failing_seconds
        ):
            return (
                f"{self.in_a_row} requests in a row failed over {failing_for_s:.1f} s, more than "
                f"{self.in_a_row_limit}"
            )
        if (
            self.over_share_since is not None
            and at_s - self.over_share_since >= rules.min_failing_seconds
        ):
            return (
                f"{self.span_failures} of the {ended} requests that ended in the last "
                f"{rules.span_seconds:.0f} s failed, more than {rules.span_failed_share:.0%}"
            )
        return None
