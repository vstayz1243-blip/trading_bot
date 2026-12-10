from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from backtesting.taxes import TaxConfig
from backtesting.models import (
    AnyStrategyConfig,
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
)
from backtesting.optimization import (
    OptimizationConfig,
    OptimizationResult,
    AnyParameterGrid,
    validate_candidate_count,
)
from backtesting.portfolio import PortfolioConfig, PortfolioResult
from backtesting.snapshots import HistoricalDataSnapshot, snapshot_checksum
from backtesting.task_handler import (
    run_backtest_task,
    run_portfolio_backtest_task,
    run_strategy_optimization_task,
    run_walk_forward_task,
)
from backtesting.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    build_windows,
)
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
        self._computing.register_cpu_handler(
            TaskType.STRATEGY_OPTIMIZATION,
            run_strategy_optimization_task,
        )
        self._computing.register_cpu_handler(
            TaskType.WALK_FORWARD_OPTIMIZATION,
            run_walk_forward_task,
        )
        self._computing.register_cpu_handler(
            TaskType.PORTFOLIO_ANALYSIS,
            run_portfolio_backtest_task,
        )

    async def submit(
        self,
        bars: Sequence[OHLCVBar],
        strategy_config: AnyStrategyConfig | None = None,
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
        strategy_config: AnyStrategyConfig | None = None,
        backtest_config: BacktestConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a verified snapshot and retain its provenance with the task."""
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshot must be a HistoricalDataSnapshot.")

        task_metadata = _snapshot_task_metadata(snapshot, metadata)

        return await self.submit(
            bars=snapshot.bars,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
            priority=priority,
            metadata=task_metadata,
        )

    async def submit_optimization(
        self,
        bars: Sequence[OHLCVBar],
        parameter_grid: AnyParameterGrid,
        backtest_config: BacktestConfig | None = None,
        optimization_config: OptimizationConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a parameter grid search over historical bars."""
        optimization_config = optimization_config or OptimizationConfig()
        validate_candidate_count(
            parameter_grid,
            optimization_config.max_candidates,
        )

        payload = {
            "bars": tuple(bars),
            "parameter_grid": parameter_grid,
            "backtest_config": backtest_config,
            "optimization_config": optimization_config,
        }

        return await self._computing.submit_task(
            TaskType.STRATEGY_OPTIMIZATION,
            payload=payload,
            priority=priority,
            metadata=dict(metadata or {}),
        )

    async def submit_snapshot_optimization(
        self,
        snapshot: HistoricalDataSnapshot,
        parameter_grid: AnyParameterGrid,
        backtest_config: BacktestConfig | None = None,
        optimization_config: OptimizationConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a grid search on a verified snapshot, keeping provenance."""
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshot must be a HistoricalDataSnapshot.")

        return await self.submit_optimization(
            bars=snapshot.bars,
            parameter_grid=parameter_grid,
            backtest_config=backtest_config,
            optimization_config=optimization_config,
            priority=priority,
            metadata=_snapshot_task_metadata(snapshot, metadata),
        )

    async def submit_walk_forward(
        self,
        bars: Sequence[OHLCVBar],
        parameter_grid: AnyParameterGrid,
        backtest_config: BacktestConfig | None = None,
        walk_forward_config: WalkForwardConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a walk-forward optimization over historical bars."""
        bars = tuple(bars)
        walk_forward_config = walk_forward_config or WalkForwardConfig()
        validate_candidate_count(
            parameter_grid,
            walk_forward_config.max_candidates,
        )
        build_windows(len(bars), walk_forward_config)

        payload = {
            "bars": bars,
            "parameter_grid": parameter_grid,
            "backtest_config": backtest_config,
            "walk_forward_config": walk_forward_config,
        }

        return await self._computing.submit_task(
            TaskType.WALK_FORWARD_OPTIMIZATION,
            payload=payload,
            priority=priority,
            metadata=dict(metadata or {}),
        )

    async def submit_snapshot_walk_forward(
        self,
        snapshot: HistoricalDataSnapshot,
        parameter_grid: AnyParameterGrid,
        backtest_config: BacktestConfig | None = None,
        walk_forward_config: WalkForwardConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
    ) -> Task:
        """Submit a walk-forward run on a verified snapshot."""
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshot must be a HistoricalDataSnapshot.")

        return await self.submit_walk_forward(
            bars=snapshot.bars,
            parameter_grid=parameter_grid,
            backtest_config=backtest_config,
            walk_forward_config=walk_forward_config,
            priority=priority,
            metadata=_snapshot_task_metadata(snapshot, metadata),
        )

    async def submit_portfolio_snapshots(
        self,
        snapshots: Mapping[str, HistoricalDataSnapshot],
        strategy_config: AnyStrategyConfig,
        portfolio_config: PortfolioConfig | None = None,
        backtest_config: BacktestConfig | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: Mapping[str, Any] | None = None,
        signal_snapshots: Mapping[str, HistoricalDataSnapshot] | None = None,
        tax_config: TaxConfig | None = None,
        always_invested: bool = False,
    ) -> Task:
        """Submit a portfolio backtest over several verified snapshots.

        ``signal_snapshots`` maps assets to proxy snapshots their signals are
        computed from; ``tax_config`` withholds tax on gains and interest.
        """
        if tax_config is not None and not isinstance(tax_config, TaxConfig):
            raise TypeError("tax_config must be a TaxConfig.")
        if not isinstance(snapshots, Mapping) or not snapshots:
            raise ValueError("snapshots must be a non-empty mapping.")
        for snapshot in snapshots.values():
            if not isinstance(snapshot, HistoricalDataSnapshot):
                raise TypeError("snapshots must map to HistoricalDataSnapshot.")
        signal_snapshots = dict(signal_snapshots or {})
        for snapshot in signal_snapshots.values():
            if not isinstance(snapshot, HistoricalDataSnapshot):
                raise TypeError("signal_snapshots must map to HistoricalDataSnapshot.")

        task_metadata = dict(metadata or {})
        if "historical_snapshots" in task_metadata:
            raise ValueError("historical_snapshots is reserved task metadata.")
        task_metadata["historical_snapshots"] = {
            asset: snapshot_checksum(snapshot)
            for asset, snapshot in snapshots.items()
        }
        if signal_snapshots:
            task_metadata["signal_snapshots"] = {
                asset: snapshot_checksum(snapshot)
                for asset, snapshot in signal_snapshots.items()
            }

        payload = {
            "assets": {
                asset: tuple(snapshot.bars) for asset, snapshot in snapshots.items()
            },
            "strategy_config": strategy_config,
            "portfolio_config": portfolio_config,
            "backtest_config": backtest_config,
            "signal_bars": {
                asset: tuple(snapshot.bars)
                for asset, snapshot in signal_snapshots.items()
            } or None,
        }
        if tax_config is not None:
            payload["tax_config"] = tax_config
        if always_invested:
            payload["always_invested"] = True
        return await self._computing.submit_task(
            TaskType.PORTFOLIO_ANALYSIS,
            payload=payload,
            priority=priority,
            metadata=task_metadata,
        )

    async def wait_for_portfolio_result(
        self,
        task_id: UUID | str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> PortfolioResult:
        """Wait for a submitted portfolio backtest and return its result."""
        return await self._wait_for(
            task_id,
            PortfolioResult,
            TaskType.PORTFOLIO_ANALYSIS,
            poll_interval,
            timeout,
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
        return await self._wait_for(
            task_id,
            BacktestResult,
            TaskType.BACKTEST,
            poll_interval,
            timeout,
        )

    async def wait_for_optimization_result(
        self,
        task_id: UUID | str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> OptimizationResult:
        """Wait for a submitted grid search and return its typed result."""
        return await self._wait_for(
            task_id,
            OptimizationResult,
            TaskType.STRATEGY_OPTIMIZATION,
            poll_interval,
            timeout,
        )

    async def wait_for_walk_forward_result(
        self,
        task_id: UUID | str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> WalkForwardResult:
        """Wait for a submitted walk-forward run and return its result."""
        return await self._wait_for(
            task_id,
            WalkForwardResult,
            TaskType.WALK_FORWARD_OPTIMIZATION,
            poll_interval,
            timeout,
        )

    async def _wait_for(
        self,
        task_id: UUID | str,
        result_type: type,
        task_type: TaskType,
        poll_interval: float,
        timeout: float | None,
    ) -> Any:
        label = task_type.value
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
                if not isinstance(task.result, result_type):
                    raise BacktestTaskError(
                        f"{label} completed without a {result_type.__name__}."
                    )
                return task.result

            if task.status is TaskStatus.FAILED:
                raise BacktestTaskError(
                    f"{label} failed: {task.error or 'unknown error'}"
                )

            if task.status is TaskStatus.CANCELLED:
                raise BacktestTaskError(f"{label} was cancelled.")

            if deadline is not None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise BacktestTimeoutError(
                        f"Waiting for {label} {task_id} timed out. "
                        "The task was not cancelled."
                    )
                await asyncio.sleep(min(poll_interval, remaining))
            else:
                await asyncio.sleep(poll_interval)


def _snapshot_task_metadata(
    snapshot: HistoricalDataSnapshot,
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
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
    return task_metadata
