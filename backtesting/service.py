from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)
from backtesting.snapshots import HistoricalDataSnapshot, snapshot_checksum
from backtesting.task_handler import run_backtest_task
from computing.models import Task, TaskPriority, TaskStatus, TaskType
from computing.orchestrator import ComputingOrchestrator


class BacktestTaskError(RuntimeError):
    """Raised when an asynchronously submitted backtest does not complete."""


class BacktestTimeoutError(BacktestTaskError):
    """Raised when waiting for a backtest exceeds the configured timeout."""


class BacktestService:
    """Typed facade for submitting historical backtests to local computing."""

    def __init__(self, computing: ComputingOrchestrator) -> None:
        self._computing = computing
        self._computing.register_cpu_handler(
            TaskType.BACKTEST,
            run_backtest_task,
        )

    async def submit(
        self,
        bars: Sequence[OHLCVBar],
        strategy_config: StrategyConfig | None = None,
        backtest_config: BacktestConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit an immutable historical-data snapshot for CPU execution."""
        payload = {
            "bars": tuple(bars),
            "strategy_config": strategy_config,
            "backtest_config": backtest_config,
        }

        return await self._computing.submit_task(
            TaskType.BACKTEST,
            payload=payload,
            priority=priority,
            metadata=dict(metadata or {}),
        )

    async def submit_snapshot(
        self,
        snapshot: HistoricalDataSnapshot,
        strategy_config: StrategyConfig | None = None,
        backtest_config: BacktestConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a verified snapshot and retain its provenance with the task."""
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshot must be a HistoricalDataSnapshot.")

        task_metadata = dict(metadata or {})
        if "historical_snapshot" in task_metadata:
            raise ValueError("historical_snapshot is reserved task metadata.")

        task_metadata["historical_snapshot"] = {
            "ticker": snapshot.metadata.ticker,
            "interval": snapshot.metadata.interval,
            "source": snapshot.metadata.source,
            "captured_at": snapshot.metadata.captured_at.isoformat(),
            "prices_adjusted": snapshot.metadata.prices_adjusted,
            "checksum_sha256": snapshot_checksum(snapshot),
        }

        return await self.submit(
            bars=snapshot.bars,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
            priority=priority,
            metadata=task_metadata,
        )

    async def cancel(self, task_id: UUID | str) -> bool:
        """Cancel a queued or running backtest through the scheduler."""
        return await self._computing.cancel_task(task_id)

    async def wait_for_result(
        self,
        task_id: UUID | str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> BacktestResult:
        """Wait for a submitted backtest and return its typed result."""
        if (
            isinstance(poll_interval, bool)
            or not isinstance(poll_interval, (int, float))
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise ValueError("poll_interval must be positive and finite.")

        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite or None.")

        deadline = (
            asyncio.get_running_loop().time() + timeout
            if timeout is not None
            else None
        )

        while True:
            task = self._computing.get_task(task_id)

            if task.status is TaskStatus.COMPLETED:
                if not isinstance(task.result, BacktestResult):
                    raise BacktestTaskError(
                        "BACKTEST completed without a BacktestResult."
                    )
                return task.result

            if task.status is TaskStatus.FAILED:
                raise BacktestTaskError(
                    f"BACKTEST failed: {task.error or 'unknown error'}"
                )

            if task.status is TaskStatus.CANCELLED:
                raise BacktestTaskError("BACKTEST was cancelled.")

            if deadline is not None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise BacktestTimeoutError(
                        f"Waiting for BACKTEST {task_id} timed out. "
                        "The task was not cancelled."
                    )
                await asyncio.sleep(min(poll_interval, remaining))
            else:
                await asyncio.sleep(poll_interval)
