"""Long-only portfolio backtest of one strategy across several assets.

All assets share one cash account. Every asset has a target weight of the
portfolio equity (equal weights by default). While an asset's strategy
signal is "invested", the asset is held at its target weight; otherwise its
share of the capital stays in cash and earns ``cash_rate``. The uninvested
share is not redistributed to other assets.

Execution follows the single-asset engine: the signal of a bar is executed
at the next bar's open, buys pay slippage and fees, sells receive the open
minus slippage and fees, and every bar is marked at its estimated
liquidation value (close minus slippage and the exit fee). On each
rebalancing bar, held positions are traded back to their target weight;
between rebalancing bars they drift with prices. Sells are executed before
buys, and if buys need more cash than is available they are scaled down
proportionally, so the account never borrows.

With ``stop_loss_pct``, every entry places a stop that far below its fill,
as in the engine: when a bar's low reaches it the whole position is sold at
the stop price, or at the open if the bar gaps below it, minus slippage and
the exit fee. Rebalancing buys do not move the stop. After a stop the asset
is only bought again on a new BUY signal, as the engine re-enters; the
always-invested benchmark never uses a stop. ``PortfolioConfig`` can make
the stop trailing (it follows the highest close since entry, set after each
close so it only acts from the next bar on) and add a cooldown of
``stop_cooldown_bars`` bars before a stopped asset may be bought again.
``run_always_invested`` tests such stops on a portfolio that is otherwise
always invested.

The bars of all assets are aligned to the timestamps they have in common, so
an asset can only be traded on bars where every asset has a price. The
indicators of each asset are computed causally on its aligned bars, and the
first ``warmup_bars`` aligned bars only feed them.

Signals can come from another price series than the traded one
(``signal_bars``), e.g. a US ETF steering its European UCITS counterpart.
Each traded bar then uses the proxy's holding state on the latest proxy bar
of the same calendar date or earlier. This is causal when the proxy's daily
bar closes before the traded asset's next open, as US closes precede the
next European open. Proxy signals are used as states (invested or not), so
after a stop the asset re-enters as soon as the proxy is still invested.

The benchmark is the same portfolio with every asset always invested,
rebalanced on the same schedule and with the same costs, so the difference
between the two is the effect of the signals alone.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from backtesting.metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_total_return,
)
from backtesting.models import AnyStrategyConfig, BacktestConfig, OHLCVBar
from backtesting.strategies import create_strategy
from backtesting.taxes import TaxAccount, TaxConfig

MAX_PORTFOLIO_ASSETS = 50
FILL_SIDES = frozenset({"BUY", "SELL"})
FILL_REASONS = frozenset({"signal", "rebalance", "stop_loss"})
# Trades smaller than this notional are skipped as rounding noise.
MIN_TRADE_NOTIONAL = 1e-6


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """How capital is split across the assets and when it is rebalanced.

    ``weights`` maps each asset to its target share of the equity; ``None``
    gives every asset ``1 / N``. The weights may sum to less than 1, the
    remainder stays in cash. ``rebalance_bars`` is the number of bars
    between rebalancing (``None`` never rebalances held positions).
    ``rebalance_tolerance`` skips rebalancing trades smaller than that share
    of the equity. ``warmup_bars`` defaults to the strategy's lookback.

    ``contribution`` adds that much cash every ``contribution_bars`` bars
    after the warm-up (a savings plan); on those bars the cash buys the
    underweight held assets, whatever the band. With ``rebalance_sells=False``
    rebalancing never sells: only cash buys underweight assets. With
    contributions, compare runs by ``money_weighted_return_pct``; the
    time-based figures include the inflows.
    """

    weights: Mapping[str, float] | None = None
    rebalance_bars: int | None = 21
    rebalance_tolerance: float = 0.0
    warmup_bars: int | None = None
    trailing_stop: bool = False
    stop_cooldown_bars: int = 0
    contribution: float = 0.0
    contribution_bars: int = 21
    rebalance_sells: bool = True

    def __post_init__(self) -> None:
        if self.weights is not None:
            if not isinstance(self.weights, Mapping) or not self.weights:
                raise ValueError("weights must be a non-empty mapping or None.")
            for asset, weight in self.weights.items():
                if not isinstance(asset, str) or not asset.strip():
                    raise ValueError("weights must be keyed by asset names.")
                if (
                    isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not 0 < weight <= 1
                ):
                    raise ValueError(
                        f"weight of {asset} must be in (0, 1]."
                    )
            if sum(self.weights.values()) > 1 + 1e-9:
                raise ValueError("weights must not sum to more than 1.")
            object.__setattr__(self, "weights", dict(self.weights))

        if self.rebalance_bars is not None and (
            isinstance(self.rebalance_bars, bool)
            or not isinstance(self.rebalance_bars, int)
            or self.rebalance_bars < 1
        ):
            raise ValueError("rebalance_bars must be a positive integer or None.")

        if (
            isinstance(self.rebalance_tolerance, bool)
            or not isinstance(self.rebalance_tolerance, (int, float))
            or not 0 <= self.rebalance_tolerance < 1
        ):
            raise ValueError("rebalance_tolerance must be in [0, 1).")

        if self.warmup_bars is not None and (
            isinstance(self.warmup_bars, bool)
            or not isinstance(self.warmup_bars, int)
            or self.warmup_bars < 0
        ):
            raise ValueError("warmup_bars must be a non-negative integer or None.")

        if not isinstance(self.trailing_stop, bool):
            raise TypeError("trailing_stop must be a bool.")
        if (
            isinstance(self.stop_cooldown_bars, bool)
            or not isinstance(self.stop_cooldown_bars, int)
            or self.stop_cooldown_bars < 0
        ):
            raise ValueError("stop_cooldown_bars must be a non-negative integer.")

        if (
            isinstance(self.contribution, bool)
            or not isinstance(self.contribution, (int, float))
            or not math.isfinite(self.contribution)
            or self.contribution < 0
        ):
            raise ValueError("contribution must be a non-negative number.")
        if (
            isinstance(self.contribution_bars, bool)
            or not isinstance(self.contribution_bars, int)
            or self.contribution_bars < 1
        ):
            raise ValueError("contribution_bars must be a positive integer.")
        if not isinstance(self.rebalance_sells, bool):
            raise TypeError("rebalance_sells must be a bool.")

    def target_weights(self, assets: Sequence[str]) -> dict[str, float]:
        if self.weights is None:
            return {asset: 1.0 / len(assets) for asset in assets}
        if set(self.weights) != set(assets):
            raise ValueError("weights must name exactly the portfolio's assets.")
        return {asset: float(self.weights[asset]) for asset in assets}


@dataclass(frozen=True, slots=True)
class PortfolioFill:
    timestamp: datetime
    asset: str
    side: str
    quantity: float
    price: float
    fee: float
    reason: str

    def __post_init__(self) -> None:
        if self.side not in FILL_SIDES:
            raise ValueError(f"side must be one of {sorted(FILL_SIDES)}.")
        if self.reason not in FILL_REASONS:
            raise ValueError(f"reason must be one of {sorted(FILL_REASONS)}.")
        if self.quantity <= 0 or self.price <= 0 or self.fee < 0:
            raise ValueError("Fill quantity and price must be positive.")


@dataclass(frozen=True, slots=True)
class PortfolioRun:
    """One simulated portfolio: the strategy or its always-invested benchmark."""

    initial_capital: float
    final_capital: float
    total_return_pct: float
    annual_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    average_exposure_pct: float
    fees_paid: float
    fills: tuple[PortfolioFill, ...] = field(default_factory=tuple)
    equity_curve: tuple[float, ...] = field(default_factory=tuple)
    exposure_curve: tuple[float, ...] = field(default_factory=tuple)
    final_quantities: Mapping[str, float] = field(default_factory=dict)
    # With a TaxConfig: tax withheld during the run (net of refunds), already
    # out of the equity curve, and the tax a sale of everything at the last
    # close would cost on top.
    taxes_paid: float = 0.0
    liquidation_tax: float = 0.0
    after_tax_annual_return_pct: float | None = None
    # Savings plan: cash added during the run, and the yearly return that
    # accounts for when it came in (after the final sale's tax, if taxed).
    contributed: float = 0.0
    money_weighted_return_pct: float | None = None

    @property
    def after_tax_final_capital(self) -> float:
        """Final capital if every position were sold and taxed at the end."""
        return self.final_capital - self.liquidation_tax


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    assets: tuple[str, ...]
    weights: Mapping[str, float]
    start: datetime
    end: datetime
    bars: int
    warmup_bars: int
    strategy: PortfolioRun
    benchmark: PortfolioRun
    # Assets whose signals came from a proxy series (signal_bars).
    proxied_assets: tuple[str, ...] = ()

    @property
    def excess_return_pct(self) -> float:
        """Strategy return minus the always-invested benchmark, in points."""
        return self.strategy.total_return_pct - self.benchmark.total_return_pct


def align_bars(
    assets: Mapping[str, Sequence[OHLCVBar]],
) -> tuple[tuple[datetime, ...], dict[str, tuple[OHLCVBar, ...]]]:
    """Keep only the timestamps that every asset has, in time order."""
    if not isinstance(assets, Mapping) or not assets:
        raise ValueError("At least one asset is required.")
    if len(assets) > MAX_PORTFOLIO_ASSETS:
        raise ValueError(f"At most {MAX_PORTFOLIO_ASSETS} assets are supported.")

    by_time: dict[str, dict[datetime, OHLCVBar]] = {}
    for asset, bars in assets.items():
        if not isinstance(asset, str) or not asset.strip():
            raise ValueError("Asset names must be non-empty strings.")
        if not bars or not all(isinstance(bar, OHLCVBar) for bar in bars):
            raise ValueError(f"{asset} needs a non-empty sequence of OHLCVBar.")
        indexed = {bar.timestamp: bar for bar in bars}
        if len(indexed) != len(bars):
            raise ValueError(f"{asset} contains duplicate timestamps.")
        by_time[asset] = indexed

    common = set.intersection(*(set(indexed) for indexed in by_time.values()))
    timestamps = tuple(sorted(common))
    if len(timestamps) < 2:
        raise ValueError("The assets share fewer than two timestamps.")

    return timestamps, {
        asset: tuple(indexed[timestamp] for timestamp in timestamps)
        for asset, indexed in by_time.items()
    }


def run_portfolio_backtest(
    assets: Mapping[str, Sequence[OHLCVBar]],
    strategy_config: AnyStrategyConfig,
    portfolio_config: PortfolioConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    signal_bars: Mapping[str, Sequence[OHLCVBar]] | None = None,
    tax_config: TaxConfig | None = None,
) -> PortfolioResult:
    """Backtest ``strategy_config`` on every asset with one shared account.

    ``signal_bars`` optionally maps traded assets to the bars their signals
    are computed from (see the module docstring). ``tax_config`` withholds
    tax on realised gains and cash interest (see ``backtesting.taxes``) in
    the strategy and the benchmark alike.
    """
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")
    portfolio_config = portfolio_config or PortfolioConfig()
    backtest_config = backtest_config or BacktestConfig()
    if not isinstance(portfolio_config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    strategy = create_strategy(strategy_config)
    timestamps, aligned = align_bars(assets)
    names = tuple(aligned)
    weights = portfolio_config.target_weights(names)

    warmup_bars = portfolio_config.warmup_bars
    if warmup_bars is None:
        warmup_bars = strategy_config.lookback_bars
    if warmup_bars >= len(timestamps) - 1:
        raise ValueError("warmup_bars leaves fewer than two bars to trade.")

    signal_bars = dict(signal_bars or {})
    unknown = set(signal_bars) - set(names)
    if unknown:
        raise ValueError(f"signal_bars name assets outside the portfolio: {sorted(unknown)}.")
    signals = {}
    for asset, bars in aligned.items():
        if asset in signal_bars:
            signals[asset] = proxy_signals(strategy, signal_bars[asset], timestamps)
        else:
            signals[asset] = list(
                strategy.generate_signals(strategy.calculate_indicators(list(bars)))
            )
    always = {asset: ["BUY"] * len(timestamps) for asset in names}

    common = dict(
        timestamps=timestamps,
        aligned=aligned,
        weights=weights,
        warmup_bars=warmup_bars,
        portfolio_config=portfolio_config,
        backtest_config=backtest_config,
        tax_config=tax_config,
    )
    return PortfolioResult(
        assets=names,
        weights=weights,
        start=timestamps[warmup_bars],
        end=timestamps[-1],
        bars=len(timestamps) - warmup_bars,
        warmup_bars=warmup_bars,
        strategy=_simulate(signals=signals, use_stops=True, **common),
        benchmark=_simulate(signals=always, use_stops=False, **common),
        proxied_assets=tuple(asset for asset in names if asset in signal_bars),
    )


def run_always_invested(
    assets: Mapping[str, Sequence[OHLCVBar]],
    portfolio_config: PortfolioConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    tax_config: TaxConfig | None = None,
) -> PortfolioResult:
    """The always-invested portfolio with the configured stop as strategy.

    The strategy holds every asset like the benchmark but uses
    ``backtest_config.stop_loss_pct`` and the stop options of
    ``portfolio_config``; after a stop (and its cooldown) the asset is
    bought again. The benchmark is the same portfolio without a stop.
    ``warmup_bars`` defaults to 0.
    """
    portfolio_config = portfolio_config or PortfolioConfig()
    backtest_config = backtest_config or BacktestConfig()
    if not isinstance(portfolio_config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")

    timestamps, aligned = align_bars(assets)
    names = tuple(aligned)
    weights = portfolio_config.target_weights(names)
    warmup_bars = portfolio_config.warmup_bars or 0
    if warmup_bars >= len(timestamps) - 1:
        raise ValueError("warmup_bars leaves fewer than two bars to trade.")
    always = {asset: ["BUY"] * len(timestamps) for asset in names}
    common = dict(
        timestamps=timestamps,
        aligned=aligned,
        weights=weights,
        signals=always,
        warmup_bars=warmup_bars,
        portfolio_config=portfolio_config,
        backtest_config=backtest_config,
        tax_config=tax_config,
    )
    return PortfolioResult(
        assets=names,
        weights=weights,
        start=timestamps[warmup_bars],
        end=timestamps[-1],
        bars=len(timestamps) - warmup_bars,
        warmup_bars=warmup_bars,
        strategy=_simulate(use_stops=True, **common),
        benchmark=_simulate(use_stops=False, **common),
    )


def proxy_signals(
    strategy,
    proxy_bars: Sequence[OHLCVBar],
    timestamps: Sequence[datetime],
) -> list[str]:
    """The proxy's holding state on each traded date, as BUY/SELL signals.

    Each traded timestamp takes the state of the latest proxy bar on the
    same calendar date or earlier; before the proxy's first signal it is
    HOLD.
    """
    proxy_bars = list(proxy_bars)
    if not proxy_bars or not all(isinstance(bar, OHLCVBar) for bar in proxy_bars):
        raise ValueError("signal bars must be a non-empty sequence of OHLCVBar.")
    raw = list(strategy.generate_signals(strategy.calculate_indicators(proxy_bars)))
    states = invested_states(raw)
    first = next((i for i, value in enumerate(raw) if value in ("BUY", "SELL")), None)
    dates = [bar.timestamp.date() for bar in proxy_bars]

    mapped = []
    for timestamp in timestamps:
        index = bisect.bisect_right(dates, timestamp.date()) - 1
        if first is None or index < first:
            mapped.append("HOLD")
        else:
            mapped.append("BUY" if states[index] else "SELL")
    return mapped


def invested_states(signals) -> list[bool]:
    """Turn BUY/SELL/HOLD signals into the desired holding state per bar."""
    states: list[bool] = []
    state = False
    for signal in signals:
        if signal == "BUY":
            state = True
        elif signal == "SELL":
            state = False
        states.append(state)
    return states


def _simulate(
    *,
    timestamps: tuple[datetime, ...],
    aligned: Mapping[str, tuple[OHLCVBar, ...]],
    weights: Mapping[str, float],
    signals: Mapping[str, Sequence[str]],
    use_stops: bool,
    warmup_bars: int,
    portfolio_config: PortfolioConfig,
    backtest_config: BacktestConfig,
    tax_config: TaxConfig | None = None,
    rebalance_indices: frozenset[int] | None = None,
) -> PortfolioRun:
    # ``rebalance_indices`` (bar indices) replaces the every-N-bars schedule
    # of ``portfolio_config``, e.g. for a rotation that rebalances on the
    # bar after each of its monthly decisions (``backtesting.momentum``).
    tax = TaxAccount(tax_config) if tax_config is not None else None
    fee_rate = backtest_config.fee_rate
    slippage_rate = backtest_config.slippage_rate
    max_order = backtest_config.max_order_value
    max_position = backtest_config.max_position_value
    rebalance_bars = portfolio_config.rebalance_bars
    tolerance = portfolio_config.rebalance_tolerance
    stop_loss_pct = backtest_config.stop_loss_pct if use_stops else None
    invested = {asset: invested_states(values) for asset, values in signals.items()}
    stop_prices: dict[str, float | None] = {asset: None for asset in aligned}
    # Set after a stop exit: the asset waits for a new BUY signal.
    stopped = {asset: False for asset in aligned}
    # Last bar index on which a stopped asset may not be bought again.
    blocked_until = {asset: -1 for asset in aligned}
    high_water: dict[str, float] = {asset: 0.0 for asset in aligned}
    trailing = portfolio_config.trailing_stop
    cooldown = portfolio_config.stop_cooldown_bars

    initial_capital = float(backtest_config.initial_capital)
    cash = initial_capital
    quantities = {asset: 0.0 for asset in aligned}
    fills: list[PortfolioFill] = []
    fees_paid = 0.0
    equity_curve: list[float] = []
    exposure_curve: list[float] = []
    contribution = float(portfolio_config.contribution)
    contribution_bars = portfolio_config.contribution_bars
    rebalance_sells = portfolio_config.rebalance_sells
    cash_flows: list[tuple[datetime, float]] = [(timestamps[warmup_bars], initial_capital)]

    # Price at the start of the current calendar year, for the Vorabpauschale:
    # the last close of the previous year if the data has one, else the
    # first available close (an approximation for the first year only).
    first_year = timestamps[warmup_bars].year
    start_index = max(
        (i for i in range(warmup_bars) if timestamps[i].year < first_year),
        default=0,
    )
    year_start = {asset: bars[start_index].close for asset, bars in aligned.items()}

    def liquidation(asset: str, price: float) -> float:
        return quantities[asset] * price * (1.0 - slippage_rate) * (1.0 - fee_rate)

    for index in range(warmup_bars, len(timestamps)):
        timestamp = timestamps[index]
        if index > 0 and cash > 0:
            before = cash
            cash *= backtest_config.cash_growth(timestamps[index - 1], timestamp)
            if tax is not None and cash > before:
                cash -= tax.interest(cash - before, timestamp)
        if (
            tax is not None
            and index > warmup_bars
            and timestamp.year != timestamps[index - 1].year
        ):
            # Vorabpauschale for the year that just ended, charged now.
            for asset, bars in aligned.items():
                year_end = bars[index - 1].close
                cash -= tax.vorabpauschale(
                    asset,
                    timestamps[index - 1].year,
                    year_start[asset],
                    year_end,
                    timestamp,
                )
                year_start[asset] = year_end

        contribution_day = (
            contribution > 0
            and index > warmup_bars
            and (index - warmup_bars) % contribution_bars == 0
        )
        if contribution_day:
            cash += contribution
            cash_flows.append((timestamp, contribution))

        opens = {asset: bars[index].open for asset, bars in aligned.items()}
        equity_open = cash + sum(liquidation(a, opens[a]) for a in aligned)
        if rebalance_indices is not None:
            rebalance_day = index in rebalance_indices
        else:
            rebalance_day = (
                rebalance_bars is not None
                and (index - warmup_bars) % rebalance_bars == 0
            )

        sells: list[tuple[str, float, str]] = []
        buys: list[tuple[str, float, str]] = []
        for asset in aligned:
            # The previous bar's signal is executed at this bar's open.
            wanted = index > 0 and invested[asset][index - 1]
            if stopped[asset]:
                previous_signal = signals[asset][index - 1] if index > 0 else "HOLD"
                if previous_signal == "BUY":
                    stopped[asset] = False
                else:
                    wanted = False
                    if previous_signal == "SELL":
                        stopped[asset] = False
            if index <= blocked_until[asset]:
                wanted = False
            held = quantities[asset] > 0
            current = quantities[asset] * opens[asset]
            target = weights[asset] * equity_open if wanted else 0.0
            if max_position is not None:
                target = min(target, max_position)

            if not wanted and held:
                sells.append((asset, quantities[asset], "signal"))
            elif wanted and not held:
                buys.append((asset, target, "signal"))
            elif wanted and held and (rebalance_day or contribution_day):
                # A deposit buys the underweight assets at once; sales to
                # rebalance only happen on rebalancing days.
                difference = target - current
                band = tolerance * equity_open
                if difference < 0:
                    if rebalance_day and rebalance_sells and -difference > band:
                        sells.append((asset, -difference / opens[asset], "rebalance"))
                elif difference > 0 and (contribution_day or difference > band):
                    buys.append((asset, difference, "rebalance"))

        for asset, quantity, reason in sells:
            quantity = min(quantity, quantities[asset])
            price = opens[asset] * (1.0 - slippage_rate)
            notional = quantity * price
            if notional < MIN_TRADE_NOTIONAL:
                continue
            fee = notional * fee_rate
            cash += notional - fee
            fees_paid += fee
            if tax is not None:
                cash -= tax.sell(asset, quantity, notional - fee, timestamp)
            quantities[asset] -= quantity
            if quantities[asset] * opens[asset] < MIN_TRADE_NOTIONAL:
                quantities[asset] = 0.0
                stop_prices[asset] = None
                if tax is not None:
                    tax.close_asset(asset)
            fills.append(
                PortfolioFill(timestamp, asset, "SELL", quantity, price, fee, reason)
            )

        if max_order is not None:
            buys = [(a, min(n, max_order), r) for a, n, r in buys]
        needed = sum(notional * (1.0 + fee_rate) for _, notional, _ in buys)
        scale = min(1.0, cash / needed) if needed > 0 else 1.0
        for asset, notional, reason in buys:
            notional *= scale
            if notional < MIN_TRADE_NOTIONAL:
                continue
            price = opens[asset] * (1.0 + slippage_rate)
            fee = notional * fee_rate
            cash = max(cash - notional - fee, 0.0)
            fees_paid += fee
            quantity = notional / price
            if tax is not None:
                tax.buy(asset, quantity, notional + fee, timestamp)
            if quantities[asset] == 0 and stop_loss_pct is not None:
                stop_prices[asset] = price * (1.0 - stop_loss_pct)
                high_water[asset] = price
            quantities[asset] += quantity
            fills.append(
                PortfolioFill(timestamp, asset, "BUY", quantity, price, fee, reason)
            )

        # Resting stops, as in the engine: a gap below the stop fills at the
        # open, otherwise at the stop once the low reaches it. A position
        # entered at this open is protected for the rest of the bar.
        for asset, bars in aligned.items():
            stop = stop_prices[asset]
            bar = bars[index]
            if stop is None or quantities[asset] <= 0 or bar.low > stop:
                continue
            price = min(bar.open, stop) * (1.0 - slippage_rate)
            quantity = quantities[asset]
            notional = quantity * price
            fee = notional * fee_rate
            cash += notional - fee
            fees_paid += fee
            if tax is not None:
                cash -= tax.sell(asset, quantity, notional - fee, timestamp)
            quantities[asset] = 0.0
            stop_prices[asset] = None
            stopped[asset] = True
            blocked_until[asset] = index + cooldown
            fills.append(
                PortfolioFill(timestamp, asset, "SELL", quantity, price, fee, "stop_loss")
            )

        closes = {asset: bars[index].close for asset, bars in aligned.items()}
        if trailing and stop_loss_pct is not None:
            # Raised after the close, so it only acts from the next bar on.
            for asset in aligned:
                if stop_prices[asset] is not None and quantities[asset] > 0:
                    high_water[asset] = max(high_water[asset], closes[asset])
                    stop_prices[asset] = max(
                        stop_prices[asset], high_water[asset] * (1.0 - stop_loss_pct)
                    )
        holdings = sum(liquidation(a, closes[a]) for a in aligned)
        equity = cash + holdings
        equity_curve.append(equity)
        exposure_curve.append(holdings / equity if equity > 0 else 0.0)

    final_capital = equity_curve[-1]
    years = (timestamps[-1] - timestamps[warmup_bars]).total_seconds() / (
        365.25 * 24 * 3600
    )
    def annualise(final: float) -> float:
        growth = final / initial_capital
        value = (growth ** (1 / years) - 1) * 100 if years > 0 and growth > 0 else 0.0
        return value if math.isfinite(value) else 0.0

    annual = annualise(final_capital)
    liquidation_tax = 0.0
    if tax is not None:
        liquidation_tax = tax.liquidation_tax(
            {a: liquidation(a, closes[a]) for a in aligned}, timestamps[-1]
        )

    contributed = sum(amount for _, amount in cash_flows[1:])
    money_weighted = None
    if contributed > 0:
        money_weighted = money_weighted_return(
            cash_flows, (timestamps[-1], final_capital - liquidation_tax)
        )

    return PortfolioRun(
        initial_capital=initial_capital,
        final_capital=final_capital,
        total_return_pct=calculate_total_return(initial_capital, final_capital),
        annual_return_pct=annual,
        max_drawdown_pct=calculate_max_drawdown(equity_curve),
        sharpe_ratio=calculate_sharpe_ratio(equity_curve),
        average_exposure_pct=sum(exposure_curve) / len(exposure_curve) * 100,
        fees_paid=fees_paid,
        fills=tuple(fills),
        equity_curve=tuple(equity_curve),
        exposure_curve=tuple(exposure_curve),
        final_quantities=dict(quantities),
        taxes_paid=tax.taxes_paid if tax is not None else 0.0,
        liquidation_tax=liquidation_tax,
        after_tax_annual_return_pct=(
            annualise(final_capital - liquidation_tax) if tax is not None else None
        ),
        contributed=contributed,
        money_weighted_return_pct=money_weighted,
    )


def money_weighted_return(
    deposits: Sequence[tuple[datetime, float]], final: tuple[datetime, float]
) -> float | None:
    """Yearly internal rate of return in percent, by bisection.

    ``deposits`` are the amounts paid in with their dates, ``final`` the
    value taken out at the end. Returns None when no rate in (-99 %, +1000 %)
    balances them.
    """
    end, value = final
    if value <= 0 or not deposits:
        return None
    seconds_per_year = 365.25 * 24 * 3600

    def surplus(rate: float) -> float:
        # Value of the deposits compounded to the end, minus the final value.
        return sum(
            amount * (1 + rate) ** ((end - when).total_seconds() / seconds_per_year)
            for when, amount in deposits
        ) - value

    low, high = -0.99, 10.0
    if surplus(low) > 0 or surplus(high) < 0:
        return None
    for _ in range(200):
        middle = (low + high) / 2
        if surplus(middle) > 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2 * 100
