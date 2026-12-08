from __future__ import annotations

from collections.abc import Sequence

from backtesting.engine import BacktestEngine
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)
from backtesting.optimization import (
    OptimizationConfig,
    OptimizationResult,
    ParameterGrid,
    run_grid_search,
)
from backtesting.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    run_walk_forward,
)


def run_backtest_task(
    *,
    bars: Sequence[OHLCVBar],
    strategy_config: StrategyConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> BacktestResult:
    """Execute a backtest from a process-safe payload."""

    if not isinstance(bars, (list, tuple)) or not bars:
        raise ValueError("bars must be a non-empty list or tuple.")

    if not all(isinstance(bar, OHLCVBar) for bar in bars):
        raise TypeError("All bars must be OHLCVBar instances.")

    if strategy_config is not None and not isinstance(
        strategy_config, StrategyConfig
    ):
        raise TypeError("strategy_config must be a StrategyConfig instance.")

    if backtest_config is not None and not isinstance(
        backtest_config, BacktestConfig
    ):
        raise TypeError("backtest_config must be a BacktestConfig instance.")

    engine = BacktestEngine(
        strategy_config=strategy_config,
        backtest_config=backtest_config,
    )

    return engine.run(list(bars))


def _validate_bars(bars: Sequence[OHLCVBar]) -> None:
    if not isinstance(bars, (list, tuple)) or not bars:
        raise ValueError("bars must be a non-empty list or tuple.")

    if not all(isinstance(bar, OHLCVBar) for bar in bars):
        raise TypeError("All bars must be OHLCVBar instances.")


def run_strategy_optimization_task(
    *,
    bars: Sequence[OHLCVBar],
    parameter_grid: ParameterGrid,
    backtest_config: BacktestConfig | None = None,
    optimization_config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Execute a parameter grid search from a process-safe payload."""

    _validate_bars(bars)

    if not isinstance(parameter_grid, ParameterGrid):
        raise TypeError("parameter_grid must be a ParameterGrid instance.")

    if backtest_config is not None and not isinstance(
        backtest_config, BacktestConfig
    ):
        raise TypeError("backtest_config must be a BacktestConfig instance.")

    if optimization_config is not None and not isinstance(
        optimization_config, OptimizationConfig
    ):
        raise TypeError(
            "optimization_config must be an OptimizationConfig instance."
        )

    return run_grid_search(
        bars,
        parameter_grid,
        backtest_config=backtest_config,
        optimization_config=optimization_config,
    )


def run_walk_forward_task(
    *,
    bars: Sequence[OHLCVBar],
    parameter_grid: ParameterGrid,
    backtest_config: BacktestConfig | None = None,
    walk_forward_config: WalkForwardConfig | None = None,
) -> WalkForwardResult:
    """Execute a walk-forward optimization from a process-safe payload."""

    _validate_bars(bars)

    if not isinstance(parameter_grid, ParameterGrid):
        raise TypeError("parameter_grid must be a ParameterGrid instance.")

    if backtest_config is not None and not isinstance(
        backtest_config, BacktestConfig
    ):
        raise TypeError("backtest_config must be a BacktestConfig instance.")

    if walk_forward_config is not None and not isinstance(
        walk_forward_config, WalkForwardConfig
    ):
        raise TypeError(
            "walk_forward_config must be a WalkForwardConfig instance."
        )

    return run_walk_forward(
        bars,
        parameter_grid,
        backtest_config=backtest_config,
        walk_forward_config=walk_forward_config,
    )
