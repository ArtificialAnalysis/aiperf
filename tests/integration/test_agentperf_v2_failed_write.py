# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import re
import shlex
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.harness.utils import AIPerfMockServer, AIPerfRunnerFn
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset

DURATION_S = 120
LARGEST_FILE_BYTES = 300_000


@pytest.fixture
def small_files() -> Iterator[None]:
    """Stands in for a full disk: a write that takes a file past the limit fails, in AIPerf's processes too."""
    import resource

    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (LARGEST_FILE_BYTES, before[1]))
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, before)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="needs a limit on file sizes")
@pytest.mark.parametrize("export_level", ["records", "raw"])
async def test_run_whose_requests_cannot_be_written_stops_and_names_the_file(
    aiperf_runner: AIPerfRunnerFn,
    aiperf_mock_server: AIPerfMockServer,
    tmp_path: Path,
    small_files: None,
    export_level: str,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=60)
    started = time.monotonic()

    # Run without AIPerfCLI, which reads the files back: the last line is cut off.
    result = await aiperf_runner(
        shlex.split(
            f"""
            profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {aiperf_mock_server.url}
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --no-server-metrics
                --concurrency 8
                --benchmark-duration {DURATION_S}
                --export-level {export_level}
                --ui none
            """
        ),
        DURATION_S + 60.0,
    )

    assert result.exit_code == 1
    log = next(result.output_dir.glob("logs/aiperf.log")).read_text()
    file = "profile_export" if export_level == "records" else "raw_records"
    assert re.search(rf"Could not write \S*{file}\S*: .*Stopping the run", log)
    assert time.monotonic() - started < DURATION_S
