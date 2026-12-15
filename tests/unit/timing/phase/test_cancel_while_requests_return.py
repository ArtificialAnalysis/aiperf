# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aiperf.common.enums import CreditPhase

from ..conftest import make_phase_config
from .test_seamless_error_callback_wiring import _orchestrator


@pytest.mark.asyncio
async def test_run_cancelled_while_its_last_requests_return_ends_without_an_error() -> (
    None
):
    """A phase that has stopped sending ends by itself once the cancel has brought its requests back. The cancel has
    emptied the list of phases by then."""
    orchestrator = _orchestrator(with_profiler_hooks=False)
    orchestrator._ordered_phase_configs = [make_phase_config(phase=CreditPhase.PROFILING)]  # fmt: skip
    orchestrator._credit_router.cancel_all_credits = AsyncMock()
    orchestrator.warning = orchestrator.debug = MagicMock()
    orchestrator.error = MagicMock()

    async def interrupted(**_: object) -> None:
        await orchestrator.cancel()

    with patch("aiperf.timing.phase_orchestrator.PhaseRunner") as runner:
        runner.return_value.publish_cancelled = AsyncMock()
        runner.return_value.run = AsyncMock(side_effect=interrupted)

        await orchestrator._execute_phases()

    runner.return_value.cancel.assert_called_once()
    orchestrator.error.assert_not_called()
