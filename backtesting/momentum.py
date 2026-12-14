"""Research only: a monthly momentum rotation across the portfolio's assets.

Roadmap Stage 4. This module is not used by the bot or any execution path;
it only compares a rotation with the static portfolio in backtests.

Rule (fixed in advance, see ``MomentumConfig``):

- **Decision:** at the close of the first trading bar of every calendar
  month, each asset is scored by its trailing return over
  ``lookback_bars`` bars (``close[t] / close[t - lookback] - 1``).
- **Selection:** the ``top_n`` highest scores (ties by name) are held with
  ``1 / top_n`` of the equity each.
- **Absolute filter:** a selected asset is only held if its score beats a
  hurdle; otherwise its slot stays in cash (earning ``cash_rate``) and is
  not given to another asset. ``"cash"`` uses what cash earned over the
  lookback at ``cash_rate``, ``"zero"`` uses 0, ``"none"`` disables it.
- **Execution:** like every portfolio backtest here (``_simulate`` in
  ``backtesting.portfolio``), the decision of bar ``t`` is executed at the
  open of bar ``t + 1`` with slippage and fees; dropped assets are sold,
  new ones bought, and continuing holdings are traded back to
  ``1 / top_n`` on that bar. The decision only uses closes up to ``t`` and
  the calendar dates of bars up to ``t``, so it is causal.

The same ``_simulate`` runs two comparisons on the same bars, costs and
tax model: the static equal-weight portfolio with the live rule (yearly,
only assets more than ``static_band`` off target) and buy-and-hold (equal
weights bought once, never rebalanced). The tax model is the one of the
static strategy (``backtesting.taxes``, including the Vorabpauschale).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backtesting.bootstrap import BootstrapConfig, BootstrapResult, bootstrap_comparison
from backtesting.metrics import calculate_max_drawdown, calculate_sharpe_ratio
from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.portfolio import (
    PortfolioConfig,
    PortfolioRun,
    _simulate,
    align_bars,
)
from backtesting.taxes import TaxConfig

ABSOLUTE_FILTERS = ("cash", "zero", "none")
BARS_PER_MONTH = 21
BARS_PER_YEAR = 252
SECONDS_PER_YEAR = 365.25 * 24 * 3600


@dataclass(frozen=True, slots=True)
class MomentumConfig:
    lookback_bars: int = 252
    top_n: int = 3
    absolute_filter: str = "cash"

    def __post_init__(self) -> None:
        for name in ("lookback_bars", "top_n"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.absolute_filter not in ABSOLUTE_FILTERS:
            raise ValueError(f"absolute_filter must be one of {ABSOLUTE_FILTERS}.")

    @property
    def label(self) -> str:
        months = self.lookback_bars / BARS_PER_MONTH
        span = f"{months:g}M" if months == int(months) else f"{self.lookback_bars}d"
        return f"{span} top {self.top_n} ({self.absolute_filter})"

    def hurdle(self, cash_rate: float) -> float | None:
        """Score an asset must beat to be held; None without a filter."""
        if self.absolute_filter == "none":
            return None
        if self.absolute_filter == "zero":
            return 0.0
        return (1.0 + cash_rate) ** (self.lookback_bars / BARS_PER_YEAR) - 1.0


@dataclass(frozen=True, slots=True)
class MomentumDecision:
    index: int
    timestamp: datetime
    scores: Mapping[str, float]
    selected: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MomentumResult:
    assets: tuple[str, ...]
    config: MomentumConfig
    # The traded bars (after the warm-up); equity curves are aligned to them.
    timestamps: tuple[datetime, ...]
    warmup_bars: int
    momentum: PortfolioRun
    static: PortfolioRun
    buy_and_hold: PortfolioRun
    # Decisions executed in the traded period, in time order.
    decisions: tuple[MomentumDecision, ...]

    @property
    def start(self) -> datetime:
        return self.timestamps[0]

    @property
    def end(self) -> datetime:
        return self.timestamps[-1]

    @property
    def years(self) -> float:
        return (self.end - self.start).total_seconds() / SECONDS_PER_YEAR

    @property
    def runs(self) -> dict[str, PortfolioRun]:
        return {
            "momentum": self.momentum,
            "static": self.static,
            "buy_and_hold": self.buy_and_hold,
        }

    @property
    def average_cash_slots(self) -> float:
        """Average number of the ``top_n`` slots left in cash per decision."""
        if not self.decisions:
            return 0.0
        empty = sum(self.config.top_n - len(d.selected) for d in self.decisions)
        return empty / len(self.decisions)


def is_decision_bar(timestamps: Sequence[datetime], index: int) -> bool:
    """True for the first bar of a calendar month (never for bar 0)."""
    if index <= 0:
        return False
    current, previous = timestamps[index], timestamps[index - 1]
    return (current.year, current.month) != (previous.year, previous.month)


def momentum_decisions(
    timestamps: Sequence[datetime],
    closes: Mapping[str, Sequence[float]],
    config: MomentumConfig,
    cash_rate: float = 0.0,
) -> list[MomentumDecision]:
    """Every monthly decision with enough history for the lookback."""
    if not isinstance(config, MomentumConfig):
        raise TypeError("config must be a MomentumConfig.")
    if not closes:
        raise ValueError("closes must name at least one asset.")
    for asset, values in closes.items():
        if len(values) != len(timestamps):
            raise ValueError(f"closes of {asset} must have one value per timestamp.")
    hurdle = config.hurdle(cash_rate)
    names = sorted(closes)
    decisions = []
    for index in range(config.lookback_bars, len(timestamps)):
        if not is_decision_bar(timestamps, index):
            continue
        scores = {
            asset: closes[asset][index] / closes[asset][index - config.lookback_bars] - 1.0
            for asset in names
        }
        ranked = sorted(names, key=lambda asset: (-scores[asset], asset))
        selected = tuple(
            asset
            for asset in ranked[: config.top_n]
            if hurdle is None or scores[asset] > hurdle
        )
        decisions.append(MomentumDecision(index, timestamps[index], scores, selected))
    return decisions


def momentum_signals(
    length: int,
    assets: Sequence[str],
    decisions: Sequence[MomentumDecision],
) -> dict[str, list[str]]:
    """BUY/SELL on decision bars, HOLD in between (as portfolio signals)."""
    signals = {asset: ["HOLD"] * length for asset in assets}
    for decision in decisions:
        for asset in assets:
            signals[asset][decision.index] = (
                "BUY" if asset in decision.selected else "SELL"
            )
    return signals


def run_momentum_backtest(
    assets: Mapping[str, Sequence[OHLCVBar]],
    config: MomentumConfig,
    backtest_config: BacktestConfig | None = None,
    tax_config: TaxConfig | None = None,
    *,
    warmup_bars: int | None = None,
    static_rebalance_bars: int = 252,
    static_band: float = 0.03,
) -> MomentumResult:
    """Simulate the rotation, the static portfolio and buy-and-hold.

    ``warmup_bars`` (default: the lookback) only feed the scores; use the
    longest lookback of all compared configurations so every run covers
    the same period. All three runs share the bars, costs and tax model.
    Stops are not part of this study, so ``stop_loss_pct`` is rejected.
    """
    if not isinstance(config, MomentumConfig):
        raise TypeError("config must be a MomentumConfig.")
    backtest_config = backtest_config or BacktestConfig()
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")
    if backtest_config.stop_loss_pct is not None:
        raise ValueError("The momentum study does not use stops.")
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")

    timestamps, aligned = align_bars(assets)
    names = tuple(aligned)
    if config.top_n > len(names):
        raise ValueError("top_n must not exceed the number of assets.")
    if warmup_bars is None:
        warmup_bars = config.lookback_bars
    if (
        isinstance(warmup_bars, bool)
        or not isinstance(warmup_bars, int)
        or warmup_bars < config.lookback_bars
    ):
        raise ValueError("warmup_bars must be an integer of at least lookback_bars.")
    if warmup_bars >= len(timestamps) - 1:
        raise ValueError("warmup_bars leaves fewer than two bars to trade.")

    closes = {asset: [bar.close for bar in bars] for asset, bars in aligned.items()}
    decisions = momentum_decisions(timestamps, closes, config, backtest_config.cash_rate)
    # A decision at bar warmup - 1 is executed at the first traded open.
    decisions = [d for d in decisions if d.index >= warmup_bars - 1]
    signals = momentum_signals(len(timestamps), names, decisions)
    always = {asset: ["BUY"] * len(timestamps) for asset in names}
    equal = {asset: 1.0 / len(names) for asset in names}

    common = dict(
        timestamps=timestamps,
        aligned=aligned,
        use_stops=False,
        warmup_bars=warmup_bars,
        backtest_config=backtest_config,
        tax_config=tax_config,
    )
    momentum = _simulate(
        weights={asset: 1.0 / config.top_n for asset in names},
        signals=signals,
        portfolio_config=PortfolioConfig(rebalance_bars=None, warmup_bars=warmup_bars),
        rebalance_indices=frozenset(
            d.index + 1 for d in decisions if d.index + 1 < len(timestamps)
        ),
        **common,
    )
    static = _simulate(
        weights=equal,
        signals=always,
        portfolio_config=PortfolioConfig(
            rebalance_bars=static_rebalance_bars,
            rebalance_tolerance=static_band,
            warmup_bars=warmup_bars,
        ),
        **common,
    )
    buy_and_hold = _simulate(
        weights=equal,
        signals=always,
        portfolio_config=PortfolioConfig(rebalance_bars=None, warmup_bars=warmup_bars),
        **common,
    )
    return MomentumResult(
        assets=names,
        config=config,
        timestamps=tuple(timestamps[warmup_bars:]),
        warmup_bars=warmup_bars,
        momentum=momentum,
        static=static,
        buy_and_hold=buy_and_hold,
        decisions=tuple(d for d in decisions if d.index + 1 < len(timestamps)),
    )


def traded_notional(run: PortfolioRun) -> float:
    """Sum of all fills' notional (price x quantity), buys and sells."""
    return sum(fill.quantity * fill.price for fill in run.fills)


def annual_turnover_pct(run: PortfolioRun, years: float) -> float:
    """One-way turnover per year in percent of the average equity.

    Half of all traded notional (a switch is one sale plus one purchase),
    divided by the average equity and the years. The initial purchase
    counts too (about 100 % / 2 / years).
    """
    if years <= 0 or not run.equity_curve:
        return 0.0
    average = sum(run.equity_curve) / len(run.equity_curve)
    if average <= 0:
        return 0.0
    return traded_notional(run) / 2.0 / average / years * 100.0


@dataclass(frozen=True, slots=True)
class SegmentMetrics:
    start: datetime
    end: datetime
    annual_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float


def segment_metrics(
    run: PortfolioRun,
    timestamps: Sequence[datetime],
    first: int,
    last: int,
) -> SegmentMetrics:
    """Metrics of the equity curve from traded bar ``first`` to ``last``.

    Uses the equity after the taxes withheld so far; a final sale is not
    taxed inside a segment. Indices refer to ``MomentumResult.timestamps``.
    """
    if not 0 <= first < last < len(run.equity_curve):
        raise ValueError("first and last must be increasing indices of the curve.")
    if len(timestamps) != len(run.equity_curve):
        raise ValueError("timestamps must match the equity curve.")
    curve = run.equity_curve[first : last + 1]
    years = (timestamps[last] - timestamps[first]).total_seconds() / SECONDS_PER_YEAR
    growth = curve[-1] / curve[0]
    annual = (growth ** (1 / years) - 1) * 100 if years > 0 and growth > 0 else 0.0
    return SegmentMetrics(
        start=timestamps[first],
        end=timestamps[last],
        annual_return_pct=annual if math.isfinite(annual) else 0.0,
        max_drawdown_pct=calculate_max_drawdown(curve),
        sharpe_ratio=calculate_sharpe_ratio(curve),
    )


def _run_summary(
    run: PortfolioRun,
    untaxed: PortfolioRun | None,
    result: MomentumResult,
) -> dict[str, Any]:
    """Plain, JSON-ready figures of one run, including both halves."""
    timestamps = result.timestamps
    middle = len(timestamps) // 2
    halves = []
    for first, last in ((0, middle), (middle, len(timestamps) - 1)):
        segment = segment_metrics(run, timestamps, first, last)
        halves.append(
            {
                "start": segment.start.isoformat(),
                "end": segment.end.isoformat(),
                "annual_return_pct": segment.annual_return_pct,
                "max_drawdown_pct": segment.max_drawdown_pct,
                "sharpe_ratio": segment.sharpe_ratio,
            }
        )
    taxed = run.after_tax_annual_return_pct is not None
    return {
        "pre_tax_annual_return_pct": (
            untaxed.annual_return_pct if untaxed is not None else run.annual_return_pct
        ),
        "annual_return_pct": run.annual_return_pct,
        "after_sale_annual_return_pct": run.after_tax_annual_return_pct,
        "max_drawdown_pct": run.max_drawdown_pct,
        "sharpe_ratio": run.sharpe_ratio,
        "annual_turnover_pct": annual_turnover_pct(run, result.years),
        "fills": len(run.fills),
        "fees_paid": run.fees_paid,
        "taxes_paid": run.taxes_paid if taxed else 0.0,
        "liquidation_tax": run.liquidation_tax if taxed else 0.0,
        "final_capital": run.final_capital,
        "halves": halves,
    }


def _bootstrap_summary(result: BootstrapResult) -> dict[str, Any]:
    return {
        comparison.metric: {
            "difference": {
                "point": comparison.difference.point,
                "low": comparison.difference.low,
                "high": comparison.difference.high,
            },
            "share_better": comparison.share_strategy_better,
            "significant": comparison.significant,
        }
        for comparison in result.comparisons
    }


def run_momentum_study(
    assets: Mapping[str, Sequence[OHLCVBar]],
    configs: Sequence[MomentumConfig],
    backtest_config: BacktestConfig | None = None,
    tax_config: TaxConfig | None = None,
    *,
    warmup_bars: int | None = None,
    static_rebalance_bars: int = 252,
    static_band: float = 0.03,
    bootstrap_config: BootstrapConfig | None = None,
) -> dict[str, Any]:
    """Every configuration against the static portfolio and buy-and-hold.

    All runs start after the same warm-up (default: the longest lookback),
    so they cover identical bars. With a tax model, each run is repeated
    without it for the pre-tax return. With ``bootstrap_config``, each
    rotation (and buy-and-hold) is bootstrapped against the static
    portfolio on the after-tax equity curves. Returns plain data.
    """
    configs = list(configs)
    if not configs or not all(isinstance(c, MomentumConfig) for c in configs):
        raise ValueError("configs must be a non-empty sequence of MomentumConfig.")
    if len(set(configs)) != len(configs):
        raise ValueError("configs must not repeat a configuration.")
    if warmup_bars is None:
        warmup_bars = max(c.lookback_bars for c in configs)
    options = dict(
        warmup_bars=warmup_bars,
        static_rebalance_bars=static_rebalance_bars,
        static_band=static_band,
    )

    results = []
    for config in configs:
        taxed = run_momentum_backtest(assets, config, backtest_config, tax_config, **options)
        untaxed = None
        if tax_config is not None:
            untaxed = run_momentum_backtest(assets, config, backtest_config, None, **options)
        results.append((config, taxed, untaxed))

    _, first, first_untaxed = results[0]
    rows = []
    for config, result, untaxed in results:
        rows.append(
            {
                "kind": "momentum",
                "label": config.label,
                "config": {
                    "lookback_bars": config.lookback_bars,
                    "top_n": config.top_n,
                    "absolute_filter": config.absolute_filter,
                },
                "decisions": len(result.decisions),
                "average_cash_slots": result.average_cash_slots,
                **_run_summary(
                    result.momentum,
                    untaxed.momentum if untaxed is not None else None,
                    result,
                ),
            }
        )
    for kind in ("static", "buy_and_hold"):
        rows.append(
            {
                "kind": kind,
                "label": kind,
                **_run_summary(
                    first.runs[kind],
                    first_untaxed.runs[kind] if first_untaxed is not None else None,
                    first,
                ),
            }
        )

    bootstrap = None
    if bootstrap_config is not None:
        static_curve = first.static.equity_curve
        compared = [(c.label, r.momentum.equity_curve) for c, r, _ in results]
        compared.append(("buy_and_hold", first.buy_and_hold.equity_curve))
        bootstrap = {
            "config": {
                "samples": bootstrap_config.samples,
                "block_bars": bootstrap_config.block_bars,
                "confidence": bootstrap_config.confidence,
                "seed": bootstrap_config.seed,
            },
            "against": "static",
            "results": {
                label: _bootstrap_summary(
                    bootstrap_comparison(curve, static_curve, bootstrap_config)
                )
                for label, curve in compared
            },
        }

    return {
        "assets": list(first.assets),
        "start": first.start.isoformat(),
        "end": first.end.isoformat(),
        "years": first.years,
        "bars": len(first.timestamps),
        "warmup_bars": first.warmup_bars,
        "static_rule": {"rebalance_bars": static_rebalance_bars, "band": static_band},
        "taxed": tax_config is not None,
        "rows": rows,
        "bootstrap": bootstrap,
    }
