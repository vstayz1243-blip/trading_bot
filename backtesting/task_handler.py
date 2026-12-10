from __future__ import annotations

from collections.abc import Mapping, Sequence

from backtesting.engine import BacktestEngine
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
    run_grid_search,
)
from backtesting.taxes import TaxConfig
from backtesting.portfolio import (
    PortfolioConfig,
    PortfolioResult,
    run_always_invested,
    run_portfolio_backtest,
)
from backtesting.strategies import spec_for_config, spec_for_grid
from backtesting.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    run_walk_forward,
)


def run_backtest_task(
    *,
    bars: Sequence[OHLCVBar],
    strategy_config: AnyStrategyConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> BacktestResult:
    """Execute a backtest from a process-safe payload."""

    if not isinstance(bars, (list, tuple)) or not bars:
        raise ValueError("bars must be a non-empty list or tuple.")

    if not all(isinstance(bar, OHLCVBar) for bar in bars):
        raise TypeError("All bars must be OHLCVBar instances.")

    if strategy_config is not None:
        spec_for_config(strategy_config)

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
    parameter_grid: AnyParameterGrid,
    backtest_config: BacktestConfig | None = None,
    optimization_config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Execute a parameter grid search from a process-safe payload."""

    _validate_bars(bars)

    spec_for_grid(parameter_grid)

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
    parameter_grid: AnyParameterGrid,
    backtest_config: BacktestConfig | None = None,
    walk_forward_config: WalkForwardConfig | None = None,
) -> WalkForwardResult:
    """Execute a walk-forward optimization from a process-safe payload."""

    _validate_bars(bars)

    spec_for_grid(parameter_grid)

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


def run_portfolio_backtest_task(
    *,
    assets: Mapping[str, Sequence[OHLCVBar]],
    strategy_config: AnyStrategyConfig,
    portfolio_config: PortfolioConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    signal_bars: Mapping[str, Sequence[OHLCVBar]] | None = None,
    tax_config: TaxConfig | None = None,
    always_invested: bool = False,
) -> PortfolioResult:
    """Execute a portfolio backtest from a process-safe payload.

    With ``always_invested`` the strategy is the always-invested portfolio
    with the configured stop instead of ``strategy_config``'s signals.
    """

    if not isinstance(assets, Mapping) or not assets:
        raise ValueError("assets must be a non-empty mapping of bar tuples.")
    for bars in assets.values():
        _validate_bars(bars)
    if signal_bars is not None:
        if not isinstance(signal_bars, Mapping):
            raise TypeError("signal_bars must be a mapping of bar tuples.")
        for bars in signal_bars.values():
            _validate_bars(bars)

    spec_for_config(strategy_config)

    if portfolio_config is not None and not isinstance(
        portfolio_config, PortfolioConfig
    ):
        raise TypeError("portfolio_config must be a PortfolioConfig instance.")

    if backtest_config is not None and not isinstance(
        backtest_config, BacktestConfig
    ):
        raise TypeError("backtest_config must be a BacktestConfig instance.")

    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig instance.")

    if not isinstance(always_invested, bool):
        raise TypeError("always_invested must be a bool.")
    if always_invested:
        if signal_bars:
            raise ValueError("always_invested does not use signal_bars.")
        return run_always_invested(
            assets,
            portfolio_config=portfolio_config,
            backtest_config=backtest_config,
            tax_config=tax_config,
        )

    return run_portfolio_backtest(
        assets,
        strategy_config,
        portfolio_config=portfolio_config,
        backtest_config=backtest_config,
        signal_bars=signal_bars,
        tax_config=tax_config,
    )
