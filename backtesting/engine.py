from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


# Imported for backwards compatibility with code that patches these names.
from backtesting.indicators import calculate_indicator_series  # noqa: F401
from backtesting.metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_total_return,
    calculate_win_rate,
)
from backtesting.models import (
    AnyStrategyConfig,
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    OpenPosition,
    OpenPosition,
    StrategyConfig,
    Trade,
)
from backtesting.strategies import create_strategy
from backtesting.strategy import SMARsiStrategy  # noqa: F401


@dataclass(slots=True)
class _Position:
    entry_time: datetime
    entry_price: float
    quantity: float
    entry_fee: float
    entry_notional: float
    stop_price: float | None


class BacktestEngine:
    """Runs a long-only backtest on historical OHLCV candles."""

    def __init__(
        self,
        strategy_config: AnyStrategyConfig | None = None,
        backtest_config: BacktestConfig | None = None,
    ) -> None:
        self.strategy_config = strategy_config or StrategyConfig()
        self.backtest_config = backtest_config or BacktestConfig()
        self.strategy = create_strategy(self.strategy_config)

    def run(
        self,
        bars: list[OHLCVBar],
        warmup_bars: int = 0,
        initial_position: OpenPosition | None = None,
    ) -> BacktestResult:
        """Run the backtest.

        The first ``warmup_bars`` bars only feed the indicators: no order is
        executed on them and they are not part of the equity curve or the
        metrics. The signal of the last warm-up bar is executed at the open
        of the first trading bar, as a live bot would act on the previous
        candle. Indicators stay causal, so warm-up bars never see later data.

        ``initial_position`` continues a position held at the end of an
        earlier run (its ``open_position``), so a chained run does not sell
        and rebuy it. ``initial_capital`` is then the total starting equity:
        the position's ``liquidation_value`` plus the cash left beside it.
        The strategy's signals decide from the first trading bar on whether
        to keep it, and the configured stop-loss applies from its entry
        price.
        """
        if not bars:
            raise ValueError("At least one OHLCV bar is required.")

        if (
            isinstance(warmup_bars, bool)
            or not isinstance(warmup_bars, int)
            or not 0 <= warmup_bars < len(bars)
        ):
            raise ValueError(
                "warmup_bars must be an integer between 0 and len(bars) - 1."
            )

        indicators = self.strategy.calculate_indicators(bars)
        signals = self.strategy.generate_signals(indicators)

        cash = float(self.backtest_config.initial_capital)
        position: _Position | None = None
        stop_loss_pct = self.backtest_config.stop_loss_pct

        if initial_position is not None:
            if not isinstance(initial_position, OpenPosition):
                raise TypeError("initial_position must be an OpenPosition.")

            cash -= initial_position.liquidation_value
            tolerance = 1e-9 * max(initial_position.liquidation_value, 1.0)
            if cash < -tolerance:
                raise ValueError(
                    "initial_capital must cover the initial position's "
                    "liquidation value."
                )
            cash = max(cash, 0.0)
            entry_notional = initial_position.quantity * initial_position.entry_price
            position = _Position(
                entry_time=initial_position.entry_time,
                entry_price=initial_position.entry_price,
                quantity=initial_position.quantity,
                entry_fee=initial_position.entry_fee,
                entry_notional=entry_notional,
                stop_price=(
                    initial_position.entry_price * (1.0 - stop_loss_pct)
                    if stop_loss_pct is not None
                    else None
                ),
            )
        trades: list[Trade] = []
        equity_curve: list[float] = []

        fee_rate = self.backtest_config.fee_rate
        slippage_rate = self.backtest_config.slippage_rate
        max_entry_notional = self.backtest_config.max_entry_notional

        def close_position(
            open_position: _Position,
            bar: OHLCVBar,
            raw_exit_price: float,
            exit_reason: str,
        ) -> float:
            execution_price = raw_exit_price * (1.0 - slippage_rate)
            exit_notional = open_position.quantity * execution_price
            exit_fee = exit_notional * fee_rate
            net_exit_proceeds = exit_notional - exit_fee

            invested_capital = (
                open_position.entry_notional + open_position.entry_fee
            )
            pnl = net_exit_proceeds - invested_capital

            return_pct = (
                pnl / invested_capital * 100.0
                if invested_capital > 0
                else 0.0
            )

            trades.append(
                Trade(
                    entry_time=open_position.entry_time,
                    exit_time=bar.timestamp,
                    entry_price=open_position.entry_price,
                    exit_price=execution_price,
                    quantity=open_position.quantity,
                    entry_fee=open_position.entry_fee,
                    exit_fee=exit_fee,
                    pnl=pnl,
                    return_pct=return_pct,
                    exit_reason=exit_reason,
                )
            )
            return net_exit_proceeds

        for index in range(warmup_bars, len(bars)):
            bar = bars[index]
            # Cash held since the previous close earns interest first, so a
            # run continued from an earlier one compounds without a gap.
            if index > 0 and cash > 0:
                cash *= self.backtest_config.cash_growth(
                    bars[index - 1].timestamp,
                    bar.timestamp,
                )
            # Execute the previous candle's signal at this candle's open.
            if index > 0:
                signal = signals.iloc[index - 1]

                if signal == "BUY" and position is None:
                    execution_price = bar.open * (1.0 + slippage_rate)
                    quantity = cash / (
                        execution_price * (1.0 + fee_rate)
                    )
                    if max_entry_notional is not None:
                        # Live limits cap the order value (price x quantity,
                        # fees excluded); the rest of the capital stays cash.
                        quantity = min(
                            quantity,
                            max_entry_notional / execution_price,
                        )

                    if quantity > 0:
                        entry_notional = quantity * execution_price
                        entry_fee = entry_notional * fee_rate

                        cash -= entry_notional + entry_fee
                        cash = max(cash, 0.0)

                        position = _Position(
                            entry_time=bar.timestamp,
                            entry_price=execution_price,
                            quantity=quantity,
                            entry_fee=entry_fee,
                            entry_notional=entry_notional,
                            stop_price=(
                                execution_price * (1.0 - stop_loss_pct)
                                if stop_loss_pct is not None
                                else None
                            ),
                        )

                elif signal == "SELL" and position is not None:
                    cash += close_position(position, bar, bar.open, "signal")
                    position = None

            # A resting stop order: a gap below the stop fills at the open,
            # otherwise the stop fills at its price once the low reaches it.
            # A position entered at this open is protected for the rest of
            # the bar (its stop lies below the entry, hence below the open).
            if (
                position is not None
                and position.stop_price is not None
                and bar.low <= position.stop_price
            ):
                stop_fill = min(bar.open, position.stop_price)
                cash += close_position(position, bar, stop_fill, "stop_loss")
                position = None

            # Mark open positions at their estimated liquidation value.
            if position is None:
                equity = cash
            else:
                liquidation_price = (
                    bar.close * (1.0 - slippage_rate)
                )
                liquidation_value = (
                    position.quantity
                    * liquidation_price
                    * (1.0 - fee_rate)
                )
                equity = cash + liquidation_value

            equity_curve.append(equity)

        open_position = None

        if position is not None:
            market_price = bars[-1].close
            liquidation_price = market_price * (1.0 - slippage_rate)
            liquidation_value = (
                position.quantity
                * liquidation_price
                * (1.0 - fee_rate)
            )
            invested_capital = position.entry_notional + position.entry_fee

            open_position = OpenPosition(
                entry_time=position.entry_time,
                entry_price=position.entry_price,
                quantity=position.quantity,
                entry_fee=position.entry_fee,
                market_price=market_price,
                liquidation_value=liquidation_value,
                unrealized_pnl=liquidation_value - invested_capital,
            )

        initial_capital = self.backtest_config.initial_capital
        final_capital = equity_curve[-1]

        total_return_pct = calculate_total_return(
            initial_capital,
            final_capital,
        )
        max_drawdown_pct = calculate_max_drawdown(equity_curve)
        sharpe_ratio = calculate_sharpe_ratio(equity_curve)
        win_rate_pct = calculate_win_rate(trades)

        return BacktestResult(
            initial_capital=initial_capital,
            final_capital=final_capital,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            win_rate_pct=win_rate_pct,
            total_trades=len(trades),
            trades=tuple(trades),
            equity_curve=tuple(equity_curve),
            open_position=open_position,
        )
