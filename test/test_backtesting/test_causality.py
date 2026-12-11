"""Look-ahead (causality) tests for the strategies and the backtests.

Every check uses synthetic, deterministic data; nothing touches the network
or a broker.

Execution model (backtesting/portfolio.py ``_simulate`` and
backtesting/engine.py ``BacktestEngine.run``): the loop over bar ``t``

- executes the signal of bar ``t - 1`` (``invested[asset][index - 1]``) at
  the open of bar ``t``,
- checks resting stops against the low of bar ``t``,
- accrues cash interest from ``t - 1`` to ``t`` and charges the
  Vorabpauschale from the close of bar ``t - 1``,
- marks the equity at the close of bar ``t`` (``equity_curve`` entry
  ``t - warmup_bars``).

Hence, if every bar from index ``k`` on is distorted (open included), the
first thing that may change is the open of bar ``k``. Everything recorded
for bars ``warmup..k-1`` must be identical: ``equity_curve[: k - warmup]``
and every fill dated ``<= timestamps[k - 1]``. Equity at bar ``k`` itself is
allowed to differ (and does, when a position is open), so the bound is tight.

If bar ``k`` keeps its open and only its high/low/close and later bars
change (and no stop is active, since stops read the low of bar ``k``), the
fills of bar ``k`` must also be identical: they are decided by the signal of
bar ``k - 1`` and priced at the unchanged open. Only bar ``k``'s close-based
signal may differ, and it is executed at bar ``k + 1``.

With a signal proxy, traded bar ``t`` uses the proxy state of the latest
proxy bar dated on or before ``t``'s calendar date. Distorting only the
proxy bars dated on or after ``date(timestamps[k])`` may change the signal
of bar ``k`` and later, executed from bar ``k + 1`` on. The traded prices are
unchanged, so ``equity_curve[: k - warmup + 1]`` (bars ``warmup..k``) and all
fills dated ``<= timestamps[k]`` must be identical.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import (
    BacktestConfig,
    OHLCVBar,
    StrategyConfig,
    TrendStrategyConfig,
)
from backtesting.portfolio import (
    PortfolioConfig,
    run_always_invested,
    run_portfolio_backtest,
)
from backtesting.signals import build_signal_report
from backtesting.strategies import STRATEGIES, create_strategy
from backtesting.taxes import TaxConfig
from test_backtesting.causality import (
    assert_same_curve_prefix,
    assert_same_fills_until,
    assert_strategy_is_causal,
    distort_assets_from,
    distort_from,
    distort_from_date,
    strategy_signals,
)

START = datetime(2020, 1, 1, tzinfo=timezone.utc)


def random_walk_bars(count=500, seed=1, start=START, hour=0):
    """Daily bars of a random walk whose drift switches every 60 bars."""
    rng = random.Random(seed)
    first = start.replace(hour=hour)
    close = 100.0
    bars = []
    for index in range(count):
        drift = 0.004 if (index // 60) % 2 == 0 else -0.004
        open_ = close * (1 + rng.gauss(0, 0.003))
        close = max(1.0, close * (1 + drift + rng.gauss(0, 0.015)))
        bars.append(
            OHLCVBar(
                timestamp=first + timedelta(days=index),
                open=open_,
                high=max(open_, close) * 1.004,
                low=min(open_, close) * 0.996,
                close=close,
                volume=1_000.0,
            )
        )
    return bars


# --- strategy level ---------------------------------------------------------

# A higher RSI entry level than the default 30 makes BUY signals frequent
# enough on a random walk to exercise real trades.
SMALL_SMA_RSI = StrategyConfig(
    sma_fast_period=5,
    sma_slow_period=15,
    rsi_period=7,
    rsi_entry_level=50.0,
    rsi_exit_level=70.0,
)

STRATEGY_CONFIGS = [
    pytest.param(StrategyConfig(), id="sma_rsi-default"),
    pytest.param(SMALL_SMA_RSI, id="sma_rsi-5-15-7"),
    pytest.param(TrendStrategyConfig(), id="sma_crossover-50-200"),
    pytest.param(TrendStrategyConfig(10, 40), id="sma_crossover-10-40"),
    pytest.param(TrendStrategyConfig(20, 100), id="sma_crossover-20-100"),
]


def test_every_registered_strategy_is_covered():
    covered = {param.values[0].strategy_name for param in STRATEGY_CONFIGS}
    assert covered == set(STRATEGIES)


@pytest.mark.parametrize("config", STRATEGY_CONFIGS)
# Seeds chosen so that even the default SMA/RSI config produces BUY signals.
@pytest.mark.parametrize("seed", [2, 7])
def test_strategy_signals_are_causal(config, seed):
    bars = random_walk_bars(seed=seed)
    strategy = create_strategy(config)

    # The check is only meaningful if the run contains real signals.
    signals = strategy_signals(strategy, bars)
    assert {"BUY", "SELL"} <= set(signals)
    assert_strategy_is_causal(
        strategy,
        bars,
        lookback=config.lookback_bars,
        name=config.strategy_name,
    )


@dataclass(frozen=True)
class PeeksAtNextClose:
    """Deliberately leaky: buys when the *next* close is higher."""

    def calculate_indicators(self, bars):
        close = pd.Series([bar.close for bar in bars], dtype="float64")
        return pd.DataFrame({"close": close, "next_close": close.shift(-1)})

    def generate_signals(self, indicators):
        rising = (indicators["next_close"] > indicators["close"]).fillna(False)
        return rising.map({True: "BUY", False: "HOLD"})


@dataclass(frozen=True)
class CentredAverage:
    """Deliberately leaky: a centred moving average uses future bars."""

    def calculate_indicators(self, bars):
        close = pd.Series([bar.close for bar in bars], dtype="float64")
        return pd.DataFrame(
            {"close": close, "centred": close.rolling(5, center=True, min_periods=1).mean()}
        )

    def generate_signals(self, indicators):
        above = indicators["close"] > indicators["centred"]
        return above.map({True: "BUY", False: "SELL"})


@pytest.mark.parametrize("strategy", [PeeksAtNextClose(), CentredAverage()])
def test_helper_detects_look_ahead(strategy):
    with pytest.raises(AssertionError, match="not causal"):
        assert_strategy_is_causal(strategy, random_walk_bars(count=60))


def test_helper_requires_at_least_two_bars():
    with pytest.raises(ValueError, match="two bars"):
        assert_strategy_is_causal(
            create_strategy(SMALL_SMA_RSI), random_walk_bars(count=1)
        )


def test_distortion_keeps_bars_valid_and_changes_prices():
    bars = random_walk_bars(count=10)
    distorted = distort_from(bars, 4)
    assert distorted[:4] == bars[:4]
    assert all(a.close != b.close for a, b in zip(bars[4:], distorted[4:]))

    kept = distort_from(bars, 4, keep_first_open=True)
    assert kept[4].open == bars[4].open
    assert kept[4].close != bars[4].close


# --- single-asset engine ----------------------------------------------------


@pytest.mark.parametrize(
    "config, backtest_config",
    [
        pytest.param(SMALL_SMA_RSI, BacktestConfig(), id="sma_rsi"),
        pytest.param(
            TrendStrategyConfig(10, 40),
            BacktestConfig(stop_loss_pct=0.03, max_order_value=5_000.0, cash_rate=0.02),
            id="sma_crossover-stop",
        ),
    ],
)
def test_engine_results_are_causal(config, backtest_config):
    bars = random_walk_bars(count=300, seed=3)
    warmup = config.lookback_bars
    engine = BacktestEngine(config, backtest_config)
    full = engine.run(bars, warmup_bars=warmup)
    assert full.total_trades > 0

    for k in (warmup + 1, 120, 200, 299):
        changed = engine.run(distort_from(bars, k), warmup_bars=warmup)
        # Bars warmup..k-1 are unaffected (see the module docstring).
        assert_same_curve_prefix(
            "engine equity", full.equity_curve, changed.equity_curve, k - warmup
        )
        last = bars[k - 1].timestamp
        assert [t for t in full.trades if t.exit_time <= last] == [
            t for t in changed.trades if t.exit_time <= last
        ]


# --- portfolio level --------------------------------------------------------


def portfolio_assets(count=500):
    return {
        "A": random_walk_bars(count=count, seed=11),
        "B": random_walk_bars(count=count, seed=12),
        "C": random_walk_bars(count=count, seed=13),
    }


PORTFOLIO_CASES = [
    pytest.param(
        TrendStrategyConfig(10, 40), PortfolioConfig(), BacktestConfig(), None,
        id="crossover-10-40-default",
    ),
    pytest.param(
        SMALL_SMA_RSI,
        PortfolioConfig(
            rebalance_bars=5,
            rebalance_tolerance=0.01,
            trailing_stop=True,
            stop_cooldown_bars=2,
        ),
        BacktestConfig(
            stop_loss_pct=0.04,
            cash_rate=0.02,
            max_order_value=2_000.0,
            max_position_value=4_000.0,
        ),
        None,
        id="sma_rsi-trailing-stop-limits",
    ),
    pytest.param(
        TrendStrategyConfig(),
        PortfolioConfig(
            weights={"A": 0.5, "B": 0.3, "C": 0.2},
            rebalance_bars=21,
            contribution=500.0,
            contribution_bars=21,
            rebalance_sells=False,
        ),
        BacktestConfig(cash_rate=0.01),
        TaxConfig(),
        id="crossover-50-200-savings-tax",
    ),
]


def _cut_points(warmup, length):
    return sorted({warmup + 1, warmup + 2, (warmup + length) // 2, length - 2, length - 1})


def _assert_portfolio_prefix(label, full, changed, timestamps, k, inclusive):
    """Compare both runs up to bar k - 1, or up to bar k if ``inclusive``."""
    warmup = full.warmup_bars
    last_index = k if inclusive else k - 1
    for run_name in ("strategy", "benchmark"):
        a, b = getattr(full, run_name), getattr(changed, run_name)
        name = f"{label} {run_name}"
        assert_same_curve_prefix(
            f"{name} equity", a.equity_curve, b.equity_curve, last_index - warmup + 1
        )
        assert_same_curve_prefix(
            f"{name} exposure", a.exposure_curve, b.exposure_curve, last_index - warmup + 1
        )
        assert_same_fills_until(name, a.fills, b.fills, timestamps[last_index])


@pytest.mark.parametrize("config, portfolio_config, backtest_config, tax", PORTFOLIO_CASES)
def test_portfolio_backtest_is_causal(config, portfolio_config, backtest_config, tax):
    assets = portfolio_assets()
    timestamps = [bar.timestamp for bar in assets["A"]]
    full = run_portfolio_backtest(
        assets, config, portfolio_config, backtest_config, tax_config=tax
    )
    warmup = full.warmup_bars
    assert any(fill.reason == "signal" for fill in full.strategy.fills)

    bound_is_tight = False
    for k in _cut_points(warmup, len(timestamps)):
        changed = run_portfolio_backtest(
            distort_assets_from(assets, timestamps[k]),
            config, portfolio_config, backtest_config, tax_config=tax,
        )
        _assert_portfolio_prefix("portfolio", full, changed, timestamps, k, inclusive=False)
        # Bar k's open is distorted: an invested portfolio must see it, which
        # shows that comparing one more bar would be wrong.
        if full.strategy.exposure_curve[k - 1 - warmup] > 0:
            assert full.strategy.equity_curve[k - warmup] != pytest.approx(
                changed.strategy.equity_curve[k - warmup]
            )
            bound_is_tight = True
    assert bound_is_tight


@pytest.mark.parametrize(
    "config",
    [pytest.param(SMALL_SMA_RSI, id="sma_rsi"), pytest.param(TrendStrategyConfig(10, 40), id="crossover")],
)
def test_portfolio_trades_of_bar_k_ignore_bar_k_close(config):
    # No stop: stops read the low of bar k, which this distortion changes.
    assets = portfolio_assets(count=300)
    timestamps = [bar.timestamp for bar in assets["A"]]
    portfolio_config = PortfolioConfig(rebalance_bars=5)
    full = run_portfolio_backtest(assets, config, portfolio_config)
    warmup = full.warmup_bars

    for k in _cut_points(warmup, len(timestamps)):
        changed = run_portfolio_backtest(
            distort_assets_from(assets, timestamps[k], keep_first_open=True),
            config, portfolio_config,
        )
        _assert_portfolio_prefix("portfolio", full, changed, timestamps, k - 1, inclusive=True)
        for run_name in ("strategy", "benchmark"):
            assert_same_fills_until(
                f"portfolio {run_name} (open of bar k kept)",
                getattr(full, run_name).fills,
                getattr(changed, run_name).fills,
                timestamps[k],
            )


@pytest.mark.parametrize(
    "portfolio_config, backtest_config",
    [
        pytest.param(PortfolioConfig(), BacktestConfig(stop_loss_pct=0.03), id="fixed-stop"),
        pytest.param(
            PortfolioConfig(
                rebalance_bars=10,
                trailing_stop=True,
                stop_cooldown_bars=3,
                contribution=250.0,
                contribution_bars=10,
                warmup_bars=5,
            ),
            BacktestConfig(stop_loss_pct=0.05, cash_rate=0.02),
            id="trailing-stop-savings",
        ),
    ],
)
def test_always_invested_is_causal(portfolio_config, backtest_config):
    assets = portfolio_assets(count=300)
    timestamps = [bar.timestamp for bar in assets["A"]]
    full = run_always_invested(assets, portfolio_config, backtest_config)
    warmup = full.warmup_bars
    assert any(fill.reason == "stop_loss" for fill in full.strategy.fills)

    for k in _cut_points(warmup, len(timestamps)):
        changed = run_always_invested(
            distort_assets_from(assets, timestamps[k]), portfolio_config, backtest_config
        )
        _assert_portfolio_prefix("always invested", full, changed, timestamps, k, inclusive=False)


# --- signal proxy -----------------------------------------------------------


def proxy_case(count=300):
    # Traded assets open in the European morning; the proxy (a US listing)
    # closes in the evening of the same calendar date.
    assets = {
        "A": random_walk_bars(count=count, seed=21, hour=9),
        "B": random_walk_bars(count=count, seed=22, hour=9),
    }
    proxy = random_walk_bars(count=count, seed=23, hour=21)
    return assets, proxy


@pytest.mark.parametrize(
    "config, backtest_config",
    [
        pytest.param(TrendStrategyConfig(10, 40), BacktestConfig(), id="crossover"),
        pytest.param(SMALL_SMA_RSI, BacktestConfig(stop_loss_pct=0.04), id="sma_rsi-stop"),
    ],
)
def test_portfolio_with_proxy_ignores_future_proxy_bars(config, backtest_config):
    assets, proxy = proxy_case()
    timestamps = [bar.timestamp for bar in assets["A"]]
    portfolio_config = PortfolioConfig(rebalance_bars=10)
    full = run_portfolio_backtest(
        assets, config, portfolio_config, backtest_config, signal_bars={"A": proxy}
    )
    warmup = full.warmup_bars
    assert full.proxied_assets == ("A",)
    assert any(f.asset == "A" and f.reason == "signal" for f in full.strategy.fills)

    any_later_change = False
    for k in _cut_points(warmup, len(timestamps)):
        distorted_proxy = distort_from_date(proxy, timestamps[k].date())
        changed = run_portfolio_backtest(
            assets, config, portfolio_config, backtest_config,
            signal_bars={"A": distorted_proxy},
        )
        # Only the proxy changed: bar k itself is still unaffected.
        _assert_portfolio_prefix("proxy portfolio", full, changed, timestamps, k, inclusive=True)
        any_later_change |= full.strategy.fills != changed.strategy.fills
    # The distortion must matter at all, otherwise the check proves nothing.
    assert any_later_change


@pytest.mark.parametrize(
    "config",
    [pytest.param(TrendStrategyConfig(10, 40), id="crossover"), pytest.param(SMALL_SMA_RSI, id="sma_rsi")],
)
def test_signal_report_ignores_proxy_bars_after_as_of(config):
    assets, proxy = proxy_case()
    for k in (120, 200, 299):
        history = {asset: bars[:k] for asset, bars in assets.items()}
        as_of = history["A"][-1].timestamp
        known = [bar for bar in proxy if bar.timestamp.date() <= as_of.date()]
        later = distort_from_date(proxy, as_of.date() + timedelta(days=1))

        expected = build_signal_report(history, config, now=as_of, signal_bars={"A": known})
        actual = build_signal_report(history, config, now=as_of, signal_bars={"A": later})
        assert actual == expected


# --- negative controls for the portfolio checks ------------------------------


class PeeksAtNextCloseBuySell(PeeksAtNextClose):
    """Deliberately leaky: BUY if the next close is higher, else SELL."""

    def generate_signals(self, indicators):
        rising = indicators["next_close"] > indicators["close"]
        return rising.map({True: "BUY", False: "SELL"})


def test_portfolio_check_detects_one_bar_peek(monkeypatch):
    # A signal of bar k - 1 that reads the close of bar k is executed at the
    # open of bar k. The full distortion changes that open too, so only the
    # "open of bar k kept" check can tell the leak from a legitimate change.
    import backtesting.portfolio as portfolio

    monkeypatch.setattr(portfolio, "create_strategy", lambda config: PeeksAtNextCloseBuySell())
    with pytest.raises(AssertionError, match="not causal"):
        test_portfolio_trades_of_bar_k_ignore_bar_k_close(TrendStrategyConfig(10, 40))


def test_portfolio_check_detects_two_bar_peek(monkeypatch):
    import backtesting.portfolio as portfolio

    monkeypatch.setattr(portfolio, "create_strategy", lambda config: CentredAverage())
    with pytest.raises(AssertionError, match="not causal"):
        test_portfolio_backtest_is_causal(
            TrendStrategyConfig(10, 40), PortfolioConfig(), BacktestConfig(), None
        )
