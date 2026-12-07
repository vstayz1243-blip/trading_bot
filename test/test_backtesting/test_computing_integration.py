import asyncio
import pickle
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.task_handler import run_backtest_task
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)
from computing.models import TaskStatus, TaskType
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_bars(closes: list[float]) -> list[OHLCVBar]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=close,
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000.0,
        )
        for index, close in enumerate(closes)
    ]


async def wait_for_terminal_status(task, timeout: float = 3.0) -> None:
    async with asyncio.timeout(timeout):
        while task.status not in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
        }:
            await asyncio.sleep(0.01)


def make_orchestrator() -> ComputingOrchestrator:
    settings = ComputingSettings(
        max_cpu_workers=1,
        max_llm_parallel=1,
        max_total_tasks=2,
        resource_check_interval=0.01,
    )
    orchestrator = ComputingOrchestrator(
        settings=settings,
        resource_manager=AlwaysAvailable(),
    )
    orchestrator.register_cpu_handler(
        TaskType.BACKTEST,
        run_backtest_task,
    )
    return orchestrator


def test_backtest_runs_in_cpu_worker_and_returns_result():
    async def run_test():
        orchestrator = make_orchestrator()
        payload = {
            "bars": make_bars([100.0] * 60),
            "strategy_config": StrategyConfig(
                sma_fast_period=10,
                sma_slow_period=20,
                rsi_period=7,
            ),
            "backtest_config": BacktestConfig(
                initial_capital=2_500.0,
                fee_rate=0.002,
                slippage_rate=0.001,
            ),
        }

        try:
            task = await orchestrator.submit_task(
                TaskType.BACKTEST,
                payload=payload,
            )
            await wait_for_terminal_status(task)

            assert task.status is TaskStatus.COMPLETED
            assert isinstance(task.result, BacktestResult)
            assert task.result.initial_capital == pytest.approx(2_500.0)
            assert task.result.final_capital == pytest.approx(2_500.0)
            assert len(task.result.equity_curve) == len(payload["bars"])
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_backtest_payload_is_process_compatible():
    payload = {
        "bars": make_bars([100.0] * 60),
        "strategy_config": StrategyConfig(
            sma_fast_period=10,
            sma_slow_period=20,
            rsi_period=7,
        ),
        "backtest_config": BacktestConfig(initial_capital=5_000.0),
    }

    restored_payload = pickle.loads(pickle.dumps(payload))

    assert restored_payload == payload


@pytest.mark.parametrize(
    "payload, expected_error",
    [
        ({"bars": []}, "bars must be a non-empty list or tuple"),
        ({"bars": ["not-an-ohlcv-bar"]}, "All bars must be OHLCVBar"),
    ],
)
def test_backtest_input_errors_are_reported_by_orchestrator(
    payload,
    expected_error,
):
    async def run_test():
        orchestrator = make_orchestrator()

        try:
            task = await orchestrator.submit_task(
                TaskType.BACKTEST,
                payload=payload,
            )
            await wait_for_terminal_status(task)

            assert task.status is TaskStatus.FAILED
            assert task.error is not None
            assert expected_error in task.error
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_backtest_engine_errors_are_reported_by_orchestrator():
    async def run_test():
        bars = make_bars([100.0, 101.0, 102.0])
        payload = {
            "bars": [bars[1], bars[0], bars[2]],
        }
        orchestrator = make_orchestrator()

        try:
            task = await orchestrator.submit_task(
                TaskType.BACKTEST,
                payload=payload,
            )
            await wait_for_terminal_status(task)

            assert task.status is TaskStatus.FAILED
            assert task.error is not None
            assert "strictly increasing" in task.error
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())
