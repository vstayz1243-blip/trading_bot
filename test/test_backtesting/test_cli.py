import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.cli import build_parser, load_snapshot, run_backtest
from backtesting.reporting import load_backtest_report
from backtesting.models import OHLCVBar
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_orchestrator() -> ComputingOrchestrator:
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


def make_snapshot() -> HistoricalDataSnapshot:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="AAPL",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(
            OHLCVBar(
                timestamp=start + timedelta(days=index),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=1_000.0,
            )
            for index in range(60)
        ),
    )


def test_cli_runs_local_snapshot_and_writes_verified_report(tmp_path):
    snapshot_path = save_json_snapshot(
        make_snapshot(),
        tmp_path / "aapl.json",
    )
    report_path = tmp_path / "aapl-report.json"
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(report_path),
            "--initial-capital",
            "2500",
            "--sma-fast-period",
            "10",
            "--sma-slow-period",
            "20",
            "--rsi-period",
            "7",
        ]
    )

    completed_path = asyncio.run(
        run_backtest(args, orchestrator_factory=make_orchestrator)
    )
    report = load_backtest_report(completed_path)

    assert completed_path == report_path
    assert report["snapshot"]["ticker"] == "AAPL"
    assert report["backtest_config"]["initial_capital"] == 2_500.0


def test_cli_rejects_unsupported_snapshot_extension(tmp_path):
    with pytest.raises(ValueError, match=".json or .csv"):
        load_snapshot(tmp_path / "aapl.txt")


def test_cli_rejects_invalid_timeout(tmp_path):
    snapshot_path = save_json_snapshot(
        make_snapshot(),
        tmp_path / "aapl.json",
    )
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "report.json"),
            "--timeout",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="timeout"):
        asyncio.run(run_backtest(args, orchestrator_factory=make_orchestrator))
