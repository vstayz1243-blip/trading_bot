import asyncio
import math
import pickle
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig
from backtesting.optimization import (
    BacktestSummary,
    OptimizationConfig,
    OptimizationObjective,
    OptimizationResult,
    ParameterGrid,
    run_grid_search,
    split_bars,
)
from backtesting.service import BacktestService
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot
from backtesting.task_handler import run_strategy_optimization_task
from computing.models import TaskStatus, TaskType
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_bars(count: int = 200) -> list[OHLCVBar]:
    """Upward trend with oscillations so that the strategy trades."""
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars = []

    for index in range(count):
        close = 100.0 + index * 0.5 + 4.0 * math.sin(index / 1.5)
        open_ = close - 0.3 * math.cos(index / 1.5)
        bars.append(
            OHLCVBar(
                timestamp=start + timedelta(days=index),
                open=open_,
                high=max(open_, close) + 0.5,
                low=min(open_, close) - 0.5,
                close=close,
                volume=1_000.0,
            )
        )

    return bars


def small_grid() -> ParameterGrid:
    return ParameterGrid(
        sma_fast_periods=(3, 5, 20),
        sma_slow_periods=(10, 20),
        rsi_periods=(5, 7),
        rsi_entry_levels=(30.0, 40.0),
        rsi_exit_levels=(60.0,),
    )


def test_grid_skips_invalid_combinations_in_deterministic_order():
    candidates = small_grid().candidates()

    # fast=20 is never shorter than slow (10 or 20); fast=5 and 3 pair with both.
    assert len(candidates) == 2 * 2 * 2 * 2
    assert all(c.sma_fast_period < c.sma_slow_period for c in candidates)
    assert candidates == small_grid().candidates()
    assert candidates[0] == StrategyConfig(
        sma_fast_period=3,
        sma_slow_period=10,
        rsi_period=5,
        rsi_entry_level=30.0,
        rsi_exit_level=60.0,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sma_fast_periods": ()},
        {"sma_fast_periods": [5]},
        {"sma_fast_periods": (0,)},
        {"sma_fast_periods": (True,)},
        {"rsi_entry_levels": (float("nan"),)},
        {"rsi_periods": (7, 7)},
        {"sma_fast_periods": (60,)},
    ],
)
def test_grid_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ParameterGrid(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_fraction": 0},
        {"train_fraction": 1},
        {"min_train_trades": -1},
        {"max_candidates": 0},
        {"max_candidates": 10**9},
        {"objective": "sharpe_ratio"},
    ],
)
def test_optimization_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        OptimizationConfig(**kwargs)


def test_split_bars_is_chronological_and_non_overlapping():
    bars = make_bars(10)

    train, test = split_bars(bars, 0.7)

    assert len(train) == 7
    assert len(test) == 3
    assert train[-1].timestamp < test[0].timestamp
    assert train + test == tuple(bars)


def test_grid_search_ranks_on_training_data_and_tests_best_out_of_sample():
    bars = make_bars()
    backtest_config = BacktestConfig(initial_capital=5_000.0)

    result = run_grid_search(
        bars,
        small_grid(),
        backtest_config=backtest_config,
        optimization_config=OptimizationConfig(train_fraction=0.6),
    )

    assert result.train_bars == 120
    assert result.test_bars == 80
    assert result.train_end < result.test_start
    assert len(result.candidates) == 16

    eligible = [c for c in result.candidates if c.eligible]
    assert eligible, "fixture should produce trading candidates"
    scores = [c.score for c in eligible]
    assert scores == sorted(scores, reverse=True)

    assert result.best_config == result.candidates[0].strategy_config
    assert result.best_candidate is result.candidates[0]

    expected_train = BacktestEngine(result.best_config, backtest_config).run(
        bars[:120]
    )
    assert result.candidates[0].train_summary == BacktestSummary.from_result(
        expected_train
    )

    expected_test = BacktestEngine(result.best_config, backtest_config).run(
        bars,
        warmup_bars=120,
    )
    assert len(result.out_of_sample_result.equity_curve) == 80
    assert result.out_of_sample_result == expected_test


def test_ranking_is_independent_of_test_segment():
    """Changing only the test segment must not change the chosen parameters."""
    bars = make_bars()
    altered = bars[:140] + [
        OHLCVBar(
            timestamp=bar.timestamp,
            open=bar.open * 3,
            high=bar.high * 3,
            low=bar.low * 3,
            close=bar.close * 3,
            volume=bar.volume,
        )
        for bar in bars[140:]
    ]
    config = OptimizationConfig(train_fraction=0.7)

    original = run_grid_search(bars, small_grid(), optimization_config=config)
    changed = run_grid_search(altered, small_grid(), optimization_config=config)

    assert original.candidates == changed.candidates
    assert original.best_config == changed.best_config
    assert original.out_of_sample_result != changed.out_of_sample_result


def test_total_return_objective_orders_by_return():
    result = run_grid_search(
        make_bars(),
        small_grid(),
        optimization_config=OptimizationConfig(
            objective=OptimizationObjective.TOTAL_RETURN,
        ),
    )

    eligible = [c for c in result.candidates if c.eligible]
    assert [c.score for c in eligible] == [
        c.train_summary.total_return_pct for c in eligible
    ]
    assert [c.score for c in eligible] == sorted(
        (c.score for c in eligible), reverse=True
    )


def test_no_eligible_candidate_returns_no_best_config():
    result = run_grid_search(
        make_bars(),
        small_grid(),
        optimization_config=OptimizationConfig(min_train_trades=10_000),
    )

    assert result.best_config is None
    assert result.best_candidate is None
    assert result.out_of_sample_result is None
    assert not any(c.eligible for c in result.candidates)


def test_grid_search_enforces_candidate_limit():
    with pytest.raises(ValueError, match="limit is 3"):
        run_grid_search(
            make_bars(),
            small_grid(),
            optimization_config=OptimizationConfig(max_candidates=3),
        )


def test_task_handler_validates_payload_and_result_is_pickleable():
    with pytest.raises(ValueError):
        run_strategy_optimization_task(bars=[], parameter_grid=small_grid())

    with pytest.raises(TypeError):
        run_strategy_optimization_task(
            bars=make_bars(),
            parameter_grid={"sma_fast_periods": (5,)},
        )

    with pytest.raises(TypeError):
        run_strategy_optimization_task(
            bars=make_bars(),
            parameter_grid=small_grid(),
            optimization_config={"train_fraction": 0.5},
        )

    result = run_strategy_optimization_task(
        bars=tuple(make_bars()),
        parameter_grid=small_grid(),
    )
    assert pickle.loads(pickle.dumps(result)) == result
    pickle.dumps(run_strategy_optimization_task)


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


def test_service_runs_snapshot_optimization_in_process_pool():
    async def run_test():
        service, orchestrator = make_service()
        bars = make_bars()
        snapshot = HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker="TEST",
                source="local-fixture",
                interval="1d",
                captured_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                prices_adjusted=True,
            ),
            bars=tuple(bars),
        )

        try:
            task = await service.submit_snapshot_optimization(
                snapshot,
                small_grid(),
                metadata={"run": "grid"},
            )
            result = await service.wait_for_optimization_result(
                task.task_id,
                timeout=60,
            )

            assert task.task_type is TaskType.STRATEGY_OPTIMIZATION
            assert task.status is TaskStatus.COMPLETED
            assert isinstance(result, OptimizationResult)
            assert result == run_grid_search(bars, small_grid())
            assert task.metadata["run"] == "grid"
            assert task.metadata["historical_snapshot"]["ticker"] == "TEST"
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_rejects_oversized_grid_before_submission():
    async def run_test():
        service, orchestrator = make_service()

        try:
            with pytest.raises(ValueError, match="limit is 2"):
                await service.submit_optimization(
                    make_bars(),
                    small_grid(),
                    optimization_config=OptimizationConfig(max_candidates=2),
                )
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())
