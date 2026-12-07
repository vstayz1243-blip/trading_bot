from __future__ import annotations

from collections.abc import Sequence

from backtesting.engine import BacktestEngine
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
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
