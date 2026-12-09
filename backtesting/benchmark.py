"""Passive benchmarks for comparing strategy results."""

from __future__ import annotations

from collections.abc import Sequence

from backtesting.metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_total_return,
)
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    OpenPosition,
)


def run_buy_and_hold(
    bars: Sequence[OHLCVBar],
    backtest_config: BacktestConfig | None = None,
) -> BacktestResult:
    """Buy at the first bar's open and hold until the last bar.

    Uses the same fee and slippage assumptions as the backtest engine: the
    entry pays slippage and fees, and every bar is marked at its estimated
    liquidation value (close minus slippage and the exit fee). Order and
    position limits cap the invested amount as in the engine; the rest stays
    cash and earns ``cash_rate``. The passive benchmark never uses a
    stop-loss.
    """
    if not bars:
        raise ValueError("At least one OHLCV bar is required.")

    config = backtest_config or BacktestConfig()
    fee_rate = config.fee_rate
    slippage_rate = config.slippage_rate
    initial_capital = float(config.initial_capital)

    entry_price = bars[0].open * (1.0 + slippage_rate)
    quantity = initial_capital / (entry_price * (1.0 + fee_rate))
    if config.max_entry_notional is not None:
        quantity = min(quantity, config.max_entry_notional / entry_price)
    entry_notional = quantity * entry_price
    entry_fee = entry_notional * fee_rate
    cash = max(initial_capital - entry_notional - entry_fee, 0.0)

    def liquidation_value(bar: OHLCVBar) -> float:
        return quantity * bar.close * (1.0 - slippage_rate) * (1.0 - fee_rate)

    # Cash left beside a capped position earns the configured interest.
    cash_values = [cash]
    for previous, bar in zip(bars, bars[1:]):
        cash_values.append(
            cash_values[-1] * config.cash_growth(previous.timestamp, bar.timestamp)
        )
    equity_curve = tuple(
        cash_value + liquidation_value(bar)
        for cash_value, bar in zip(cash_values, bars)
    )
    final_value = liquidation_value(bars[-1])

    return BacktestResult(
        initial_capital=initial_capital,
        final_capital=equity_curve[-1],
        total_return_pct=calculate_total_return(
            initial_capital,
            equity_curve[-1],
        ),
        max_drawdown_pct=calculate_max_drawdown(equity_curve),
        sharpe_ratio=calculate_sharpe_ratio(equity_curve),
        win_rate_pct=0.0,
        total_trades=0,
        trades=(),
        equity_curve=equity_curve,
        open_position=OpenPosition(
            entry_time=bars[0].timestamp,
            entry_price=entry_price,
            quantity=quantity,
            entry_fee=entry_fee,
            market_price=bars[-1].close,
            liquidation_value=final_value,
            unrealized_pnl=final_value - entry_notional - entry_fee,
        ),
    )
