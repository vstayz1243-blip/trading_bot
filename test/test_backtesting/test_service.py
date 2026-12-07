import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig
from backtesting.service import (
    BacktestService,
    BacktestTaskError,
    BacktestTimeoutError,
)
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot
from computing.models import TaskStatus
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


class NeverAvailable:
    def can_start(self, *args):
        return False


def make_bars() -> list[OHLCVBar]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1_000.0,
        )
        for index in range(60)
    ]


def make_service() -> tuple[BacktestService, ComputingOrchestrator]:
    orchestrator = ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )
    return BacktestService(orchestrator), orchestrator


def test_service_submits_historical_snapshot_and_returns_backtest_result():
    async def run_test():
        service, orchestrator = make_service()
        bars = make_bars()

        try:
            task = await service.submit(
                bars=bars,
                strategy_config=StrategyConfig(
                    sma_fast_period=10,
                    sma_slow_period=20,
                    rsi_period=7,
                ),
                backtest_config=BacktestConfig(initial_capital=4_000.0),
                metadata={"source": "local-fixture"},
            )
            bars.clear()

            result = await service.wait_for_result(task.task_id)

            assert task.status is TaskStatus.COMPLETED
            assert result.initial_capital == pytest.approx(4_000.0)
            assert len(result.equity_curve) == 60
            assert task.metadata == {"source": "local-fixture"}
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_surfaces_failed_backtests():
    async def run_test():
        service, orchestrator = make_service()

        try:
            task = await service.submit(bars=[])

            with pytest.raises(
                BacktestTaskError,
                match="bars must be a non-empty list or tuple",
            ):
                await service.wait_for_result(task.task_id)

            assert task.status is TaskStatus.FAILED
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_submits_snapshot_with_provenance_metadata():
    async def run_test():
        service, orchestrator = make_service()
        snapshot = HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker="AAPL",
                interval="1d",
                source="local-fixture",
                captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
                prices_adjusted=True,
            ),
            bars=tuple(make_bars()),
        )

        try:
            task = await service.submit_snapshot(snapshot)
            result = await service.wait_for_result(task.task_id)

            provenance = task.metadata["historical_snapshot"]
            assert result.initial_capital == pytest.approx(10_000.0)
            assert provenance["ticker"] == "AAPL"
            assert provenance["interval"] == "1d"
            assert provenance["checksum_sha256"]
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_timeout_does_not_cancel_backtest():
    async def run_test():
        orchestrator = ComputingOrchestrator(
            settings=ComputingSettings(
                max_cpu_workers=1,
                max_llm_parallel=1,
                max_total_tasks=2,
                resource_check_interval=0.01,
            ),
            resource_manager=NeverAvailable(),
        )
        service = BacktestService(orchestrator)

        try:
            task = await service.submit(bars=make_bars())

            with pytest.raises(BacktestTimeoutError, match="not cancelled"):
                await service.wait_for_result(task.task_id, timeout=0.05)

            assert task.status is TaskStatus.QUEUED

            assert await service.cancel(task.task_id) is True
            assert task.status is TaskStatus.CANCELLED
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_rejects_invalid_timeouts():
    service, orchestrator = make_service()

    async def run_test():
        try:
            for timeout in (0, -1, float("inf"), float("nan"), True):
                with pytest.raises(ValueError, match="timeout"):
                    await service.wait_for_result("missing-task", timeout=timeout)
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


@pytest.mark.parametrize("poll_interval", [0, -0.1, float("inf"), True])
def test_service_rejects_invalid_poll_intervals(poll_interval):
    service, orchestrator = make_service()

    async def run_test():
        try:
            with pytest.raises(ValueError, match="poll_interval"):
                await service.wait_for_result("missing-task", poll_interval)
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())
