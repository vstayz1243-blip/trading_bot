"""Read-only report of what the portfolio strategy would do next.

The report evaluates exactly the decision rule of the portfolio backtest at
the last bar the assets have in common: for each asset, whether it should be
invested at the next open, its target weight, and the latest indicator
values. Given current holdings and cash it also estimates the orders that
would bring the portfolio to its targets, priced at the last close.

With ``stop_loss_pct``, every estimated entry carries the stop price the
backtest would place below its fill. The report cannot see whether a held
position was stopped out; the holdings typed in are taken as the truth. An
asset whose signal still says "invested" but which is not held only gets an
entry order on a fresh BUY signal, as the backtest re-enters after a stop;
otherwise it is listed as waiting for one.

Nothing here talks to a broker, reads credentials or submits an order. The
estimated orders are information for a human, not instructions for the bot.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from backtesting.models import AnyStrategyConfig, BacktestConfig, OHLCVBar
from backtesting.portfolio import PortfolioConfig, align_bars, invested_states
from backtesting.strategies import create_strategy

# A report is flagged as stale when its last bar is older than this.
STALE_AFTER_DAYS = 5
ORDER_REASONS = frozenset({"entry", "exit", "rebalance"})


@dataclass(frozen=True, slots=True)
class AssetSignal:
    asset: str
    invested: bool
    # When the current state began (first bar of the run); None if the
    # indicators never produced a signal. If the state already held on the
    # first bar with a signal, the data does not show when it began and
    # ``state_since_is_lower_bound`` is True.
    state_since: datetime | None
    last_close: float
    target_weight: float
    indicators: Mapping[str, float | None] = field(default_factory=dict)
    # Latest timestamp in the asset's own data, which may be later than the
    # common as-of timestamp when the snapshots end on different bars.
    latest_own_bar: datetime | None = None
    state_since_is_lower_bound: bool = False
    last_signal: str = "HOLD"
    # True when the state and indicators come from a proxy series.
    proxied: bool = False


@dataclass(frozen=True, slots=True)
class EstimatedOrder:
    asset: str
    side: str
    quantity: float
    estimated_price: float
    estimated_notional: float
    reason: str
    # Stop the backtest would place below the entry fill, estimated from the
    # last close plus slippage.
    stop_price: float | None = None

    def __post_init__(self) -> None:
        if self.side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL.")
        if self.reason not in ORDER_REASONS:
            raise ValueError(f"reason must be one of {sorted(ORDER_REASONS)}.")


@dataclass(frozen=True, slots=True)
class SignalReport:
    as_of: datetime
    strategy_name: str
    signals: tuple[AssetSignal, ...]
    invested_weight: float
    stale: bool
    misaligned_assets: tuple[str, ...] = ()
    equity: float | None = None
    orders: tuple[EstimatedOrder, ...] = ()
    # Invested by signal but not held: with a stop-loss they wait for a new
    # BUY signal before an entry, as the backtest does after a stop.
    awaiting_buy: tuple[str, ...] = ()


def build_signal_report(
    assets: Mapping[str, Sequence[OHLCVBar]],
    strategy_config: AnyStrategyConfig,
    portfolio_config: PortfolioConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    *,
    holdings: Mapping[str, float] | None = None,
    cash: float | None = None,
    now: datetime | None = None,
    signal_bars: Mapping[str, Sequence[OHLCVBar]] | None = None,
) -> SignalReport:
    """Evaluate the portfolio decision rule at the last common bar.

    ``signal_bars`` maps assets to proxy series their signals come from, as
    in ``run_portfolio_backtest``: the proxy's bars up to the as-of date
    decide the state, and the indicators shown are the proxy's.
    """
    portfolio_config = portfolio_config or PortfolioConfig()
    backtest_config = backtest_config or BacktestConfig()
    if not isinstance(portfolio_config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")
    if (holdings is None) != (cash is None):
        raise ValueError("holdings and cash must be given together.")

    strategy = create_strategy(strategy_config)
    timestamps, aligned = align_bars(assets)
    names = tuple(aligned)
    weights = portfolio_config.target_weights(names)
    if len(timestamps) < strategy_config.lookback_bars:
        raise ValueError(
            "Not enough common bars for the strategy's indicators "
            f"({len(timestamps)} < {strategy_config.lookback_bars})."
        )

    signal_bars = dict(signal_bars or {})
    unknown = set(signal_bars) - set(names)
    if unknown:
        raise ValueError(f"signal_bars name assets outside the portfolio: {sorted(unknown)}.")

    as_of = timestamps[-1]
    signals = []
    for asset in names:
        bars = aligned[asset]
        proxied = asset in signal_bars
        if proxied:
            source = [
                bar for bar in signal_bars[asset]
                if bar.timestamp.date() <= as_of.date()
            ]
            if len(source) < strategy_config.lookback_bars:
                raise ValueError(f"Not enough signal bars for {asset}.")
        else:
            source = list(bars)
        source_times = [bar.timestamp for bar in source]
        indicators = strategy.calculate_indicators(source)
        raw_signals = strategy.generate_signals(indicators)
        states = invested_states(raw_signals)
        first_signal = next(
            (i for i, value in enumerate(raw_signals) if value in ("BUY", "SELL")),
            None,
        )
        invested = states[-1]
        since_index = len(states) - 1
        while since_index > 0 and states[since_index - 1] == invested:
            since_index -= 1
        never_signalled = not invested and all(not state for state in states)
        last_row = indicators.iloc[-1]
        signals.append(
            AssetSignal(
                asset=asset,
                invested=invested,
                state_since=None if never_signalled else source_times[since_index],
                last_close=bars[-1].close,
                target_weight=weights[asset] if invested else 0.0,
                indicators={
                    column: (
                        None
                        if not math.isfinite(float(last_row[column]))
                        else float(last_row[column])
                    )
                    for column in indicators.columns
                },
                latest_own_bar=max(bar.timestamp for bar in assets[asset]),
                state_since_is_lower_bound=(
                    not never_signalled and since_index == first_signal
                ),
                # Proxy signals are used as states, as in the backtest.
                last_signal=(
                    ("BUY" if invested else "SELL")
                    if proxied and first_signal is not None
                    else str(raw_signals.iloc[-1])
                ),
                proxied=proxied,
            )
        )

    now = now or datetime.now(timezone.utc)
    reference = as_of if as_of.tzinfo is not None else as_of.replace(tzinfo=timezone.utc)
    stale = (now - reference).days > STALE_AFTER_DAYS
    misaligned = tuple(
        signal.asset for signal in signals if signal.latest_own_bar != as_of
    )

    equity = None
    orders: tuple[EstimatedOrder, ...] = ()
    awaiting: tuple[str, ...] = ()
    if holdings is not None:
        equity, orders, awaiting = _estimate_orders(
            signals,
            holdings,
            cash,
            weights,
            portfolio_config,
            backtest_config,
        )

    return SignalReport(
        as_of=as_of,
        strategy_name=strategy_config.strategy_name,
        signals=tuple(signals),
        invested_weight=sum(signal.target_weight for signal in signals),
        stale=stale,
        misaligned_assets=misaligned,
        equity=equity,
        orders=orders,
        awaiting_buy=awaiting,
    )


def _estimate_orders(
    signals: Sequence[AssetSignal],
    holdings: Mapping[str, float],
    cash: float,
    weights: Mapping[str, float],
    portfolio_config: PortfolioConfig,
    backtest_config: BacktestConfig,
) -> tuple[float, tuple[EstimatedOrder, ...], tuple[str, ...]]:
    names = {signal.asset for signal in signals}
    unknown = set(holdings) - names
    if unknown:
        raise ValueError(f"Holdings name assets outside the portfolio: {sorted(unknown)}.")
    for asset, quantity in holdings.items():
        if (
            isinstance(quantity, bool)
            or not isinstance(quantity, (int, float))
            or not math.isfinite(quantity)
            or quantity < 0
        ):
            raise ValueError(f"Holding of {asset} must be a non-negative number.")
    if (
        isinstance(cash, bool)
        or not isinstance(cash, (int, float))
        or not math.isfinite(cash)
        or cash < 0
    ):
        raise ValueError("cash must be a non-negative number.")

    equity = float(cash) + sum(
        holdings.get(signal.asset, 0.0) * signal.last_close for signal in signals
    )
    max_position = backtest_config.max_position_value
    max_order = backtest_config.max_order_value
    tolerance = portfolio_config.rebalance_tolerance
    stop_loss_pct = backtest_config.stop_loss_pct
    slippage_rate = backtest_config.slippage_rate

    orders = []
    awaiting = []
    for signal in signals:
        quantity = float(holdings.get(signal.asset, 0.0))
        current = quantity * signal.last_close
        target = weights[signal.asset] * equity if signal.invested else 0.0
        if max_position is not None:
            target = min(target, max_position)

        if not signal.invested:
            if quantity > 0:
                orders.append(_order(signal, "SELL", current, "exit"))
            continue

        difference = target - current
        if quantity == 0:
            if stop_loss_pct is not None and signal.last_signal != "BUY":
                awaiting.append(signal.asset)
                continue
            reason = "entry"
        elif abs(difference) <= tolerance * equity:
            continue
        else:
            reason = "rebalance"
        if difference > 0 and max_order is not None:
            difference = min(difference, max_order)
        if difference == 0:
            continue
        side = "BUY" if difference > 0 else "SELL"
        stop_price = None
        if reason == "entry" and stop_loss_pct is not None:
            stop_price = signal.last_close * (1.0 + slippage_rate) * (1.0 - stop_loss_pct)
        orders.append(_order(signal, side, abs(difference), reason, stop_price))

    # Sells first, as the backtest executes them.
    orders.sort(key=lambda order: order.side != "SELL")
    return equity, tuple(orders), tuple(awaiting)


def _order(
    signal: AssetSignal,
    side: str,
    notional: float,
    reason: str,
    stop_price: float | None = None,
) -> EstimatedOrder:
    return EstimatedOrder(
        asset=signal.asset,
        side=side,
        quantity=notional / signal.last_close,
        estimated_price=signal.last_close,
        estimated_notional=notional,
        reason=reason,
        stop_price=stop_price,
    )
