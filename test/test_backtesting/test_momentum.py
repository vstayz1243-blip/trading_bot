"""Momentum rotation (research only, roadmap Stage 4).

Synthetic, deterministic data only; nothing touches the network or a broker.
"""

from __future__ import annotations

import ast
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.momentum import (
    MomentumConfig,
    annual_turnover_pct,
    is_decision_bar,
    momentum_decisions,
    momentum_signals,
    run_momentum_backtest,
    run_momentum_study,
    segment_metrics,
)
from backtesting.portfolio import PortfolioConfig, run_always_invested
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)
from backtesting.taxes import GERMAN_TAX_RATE, TaxConfig
from test_backtesting.causality import (
    assert_same_curve_prefix,
    assert_same_fills_until,
    distort_assets_from,
)

# 2021-01-29 + 3 days = 2021-02-01, + 31 days = 2021-03-01.
HAND_START = datetime(2021, 1, 29, tzinfo=timezone.utc)
HAND_LENGTH = 40
FEB_1, MAR_1 = 3, 31


def flat_bar(timestamp: datetime, price: float) -> OHLCVBar:
    return OHLCVBar(
        timestamp=timestamp,
        open=price,
        high=price * 1.01,
        low=price * 0.99,
        close=price,
        volume=1_000.0,
    )


def hand_closes() -> dict[str, list[float]]:
    """Prices chosen so the two decisions can be ranked by hand.

    Feb 1 (lookback 2 bars): A +10 %, B +5 %, D +5 % (tie with B), C -10 %.
    Mar 1: C +100 %, A, B and D 0 %.
    """
    closes = {asset: [100.0] * HAND_LENGTH for asset in "ABCD"}
    for index in range(FEB_1, HAND_LENGTH):
        closes["A"][index] = 110.0 if index < 20 else 130.0
        closes["B"][index] = 105.0
        closes["D"][index] = 105.0
        closes["C"][index] = 90.0 if index < MAR_1 else (180.0 if index < 35 else 200.0)
    return closes


def hand_timestamps() -> list[datetime]:
    return [HAND_START + timedelta(days=i) for i in range(HAND_LENGTH)]


def hand_assets(names: str = "ABCD") -> dict[str, list[OHLCVBar]]:
    closes = hand_closes()
    timestamps = hand_timestamps()
    return {
        asset: [flat_bar(t, price) for t, price in zip(timestamps, closes[asset])]
        for asset in names
    }


def random_assets(count: int = 420, seed: int = 3) -> dict[str, list[OHLCVBar]]:
    """Three random walks with different, switching drifts."""
    rng = random.Random(seed)
    start = datetime(2020, 10, 1, tzinfo=timezone.utc)
    assets = {}
    for number, asset in enumerate(("X", "Y", "Z")):
        close = 100.0
        bars = []
        for index in range(count):
            drift = 0.003 * math.sin(index / (40 + 15 * number) + number)
            open_ = close * (1 + rng.gauss(0, 0.003))
            close = max(1.0, close * (1 + drift + rng.gauss(0, 0.012)))
            bars.append(
                OHLCVBar(
                    timestamp=start + timedelta(days=index),
                    open=open_,
                    high=max(open_, close) * 1.004,
                    low=min(open_, close) * 0.996,
                    close=close,
                    volume=1_000.0,
                )
            )
        assets[asset] = bars
    return assets


# --- configuration and decisions ----------------------------------------------


def test_config_validation_and_hurdle():
    with pytest.raises(ValueError):
        MomentumConfig(lookback_bars=0)
    with pytest.raises(ValueError):
        MomentumConfig(top_n=True)
    with pytest.raises(ValueError):
        MomentumConfig(absolute_filter="sometimes")
    assert MomentumConfig(252, 3, "cash").hurdle(0.01) == pytest.approx(0.01)
    assert MomentumConfig(126, 3, "cash").hurdle(0.01) == pytest.approx(1.01**0.5 - 1)
    assert MomentumConfig(126, 3, "zero").hurdle(0.05) == 0.0
    assert MomentumConfig(126, 3, "none").hurdle(0.05) is None
    assert MomentumConfig(189, 2).label == "9M top 2 (cash)"


def test_decision_bars_are_the_first_bar_of_each_month():
    timestamps = [
        datetime(2020, 12, 30),
        datetime(2020, 12, 31),
        datetime(2021, 1, 4),
        datetime(2021, 1, 5),
        datetime(2021, 2, 1),
    ]
    flags = [is_decision_bar(timestamps, i) for i in range(len(timestamps))]
    assert flags == [False, False, True, False, True]


def test_decisions_rank_by_trailing_return_by_hand():
    closes = hand_closes()
    timestamps = hand_timestamps()
    decisions = momentum_decisions(timestamps, closes, MomentumConfig(2, 2, "none"))
    assert [d.index for d in decisions] == [FEB_1, MAR_1]
    feb, mar = decisions
    assert feb.timestamp == datetime(2021, 2, 1, tzinfo=timezone.utc)
    assert feb.scores == pytest.approx({"A": 0.10, "B": 0.05, "C": -0.10, "D": 0.05})
    # B and D tie at +5 %; the tie goes to the name that sorts first.
    assert feb.selected == ("A", "B")
    assert mar.scores == pytest.approx({"A": 0.0, "B": 0.0, "C": 1.0, "D": 0.0})
    assert mar.selected == ("C", "A")


def test_absolute_filter_leaves_slots_in_cash():
    closes = hand_closes()
    timestamps = hand_timestamps()

    def selected(top_n, absolute_filter, cash_rate=0.0):
        decisions = momentum_decisions(
            timestamps, closes, MomentumConfig(2, top_n, absolute_filter), cash_rate
        )
        return [d.selected for d in decisions]

    assert selected(4, "none") == [("A", "B", "D", "C"), ("C", "A", "B", "D")]
    # Zero: C (-10 %) in February and the flat assets in March drop out.
    assert selected(4, "zero") == [("A", "B", "D"), ("C",)]
    # Cash at 1000 % p.a. over 2 bars is a hurdle of about 1.9 %: same here.
    assert selected(4, "cash", cash_rate=10.0) == [("A", "B", "D"), ("C",)]
    # A hurdle above every score empties the portfolio.
    assert selected(4, "cash", cash_rate=1e40) == [(), ()]


def test_signals_only_change_on_decision_bars():
    closes = hand_closes()
    decisions = momentum_decisions(hand_timestamps(), closes, MomentumConfig(2, 2, "none"))
    signals = momentum_signals(HAND_LENGTH, tuple("ABCD"), decisions)
    assert signals["A"][FEB_1] == "BUY" and signals["A"][MAR_1] == "BUY"
    assert signals["B"][FEB_1] == "BUY" and signals["B"][MAR_1] == "SELL"
    assert signals["C"][FEB_1] == "SELL" and signals["C"][MAR_1] == "BUY"
    for asset in "ABCD":
        others = [s for i, s in enumerate(signals[asset]) if i not in (FEB_1, MAR_1)]
        assert set(others) == {"HOLD"}


# --- execution, costs and tax ----------------------------------------------------


def test_decision_is_executed_at_the_next_open_with_costs():
    config = BacktestConfig(initial_capital=10_000.0, fee_rate=0.001, slippage_rate=0.002)
    result = run_momentum_backtest(
        hand_assets(), MomentumConfig(2, 2, "none"), config, warmup_bars=2
    )
    timestamps = hand_timestamps()
    fills = result.momentum.fills
    by_day = {}
    for fill in fills:
        by_day.setdefault(fill.timestamp, []).append((fill.side, fill.asset, fill.reason))
    # Nothing on the decision bars themselves.
    assert timestamps[FEB_1] not in by_day and timestamps[MAR_1] not in by_day
    assert sorted(by_day[timestamps[FEB_1 + 1]]) == [
        ("BUY", "A", "signal"),
        ("BUY", "B", "signal"),
    ]
    march = by_day[timestamps[MAR_1 + 1]]
    assert ("SELL", "B", "signal") in march and ("BUY", "C", "signal") in march
    # A is kept and traded back towards half of the equity.
    assert any(asset == "A" and reason == "rebalance" for _, asset, reason in march)
    assert set(by_day) == {timestamps[FEB_1 + 1], timestamps[MAR_1 + 1]}

    opens = {a: [bar.open for bar in bars] for a, bars in hand_assets().items()}
    index = {t: i for i, t in enumerate(timestamps)}
    for fill in fills:
        open_ = opens[fill.asset][index[fill.timestamp]]
        factor = 1 + 0.002 if fill.side == "BUY" else 1 - 0.002
        assert fill.price == pytest.approx(open_ * factor)
        assert fill.fee == pytest.approx(fill.quantity * fill.price * 0.001)
    assert result.momentum.fees_paid == pytest.approx(sum(f.fee for f in fills))
    # Equal halves after the February buys (all the cash, net of fees).
    first_buys = [f for f in fills if f.timestamp == timestamps[FEB_1 + 1]]
    notionals = [f.quantity * f.price for f in first_buys]
    assert notionals[0] == pytest.approx(notionals[1])
    assert sum(n + f.fee for n, f in zip(notionals, first_buys)) == pytest.approx(10_000.0)


def test_turnover_counts_half_of_all_traded_notional():
    result = run_momentum_backtest(
        hand_assets(), MomentumConfig(2, 1, "none"), BacktestConfig(), warmup_bars=2
    )
    run = result.momentum
    traded = sum(f.quantity * f.price for f in run.fills)
    average = sum(run.equity_curve) / len(run.equity_curve)
    assert annual_turnover_pct(run, 2.0) == pytest.approx(traded / 2 / average / 2 * 100)
    assert annual_turnover_pct(run, 0.0) == 0.0


def test_sale_at_a_gain_is_taxed_with_the_partial_exemption():
    # Top 1: A is bought on Feb 2 at 110 and sold on Mar 2 at 130 for C.
    tax = TaxConfig(allowance=0.0, exemptions={"A": 0.3})
    backtest_config = BacktestConfig(fee_rate=0.001, slippage_rate=0.001)
    result = run_momentum_backtest(
        hand_assets(), MomentumConfig(2, 1, "none"), backtest_config, tax, warmup_bars=2
    )
    run = result.momentum
    buy = next(f for f in run.fills if f.asset == "A" and f.side == "BUY")
    sell = next(f for f in run.fills if f.asset == "A" and f.side == "SELL")
    assert sell.quantity == pytest.approx(buy.quantity)
    cost = buy.quantity * buy.price + buy.fee
    proceeds = sell.quantity * sell.price - sell.fee
    expected = GERMAN_TAX_RATE * 0.7 * (proceeds - cost)
    assert expected > 0
    assert run.taxes_paid == pytest.approx(expected)
    # C, still held, is only taxed on a final sale.
    assert run.liquidation_tax > 0
    untaxed = run_momentum_backtest(
        hand_assets(), MomentumConfig(2, 1, "none"), backtest_config, None, warmup_bars=2
    )
    assert untaxed.momentum.final_capital > run.final_capital


def test_cash_filter_keeps_a_falling_market_in_cash():
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    assets = {
        asset: [
            flat_bar(start + timedelta(days=i), 100.0 * (1 - rate) ** i)
            for i in range(150)
        ]
        for asset, rate in (("A", 0.001), ("B", 0.002), ("C", 0.003))
    }
    config = BacktestConfig(initial_capital=1_000.0, cash_rate=0.02)
    result = run_momentum_backtest(assets, MomentumConfig(10, 2, "cash"), config)
    assert result.decisions and all(d.selected == () for d in result.decisions)
    assert result.momentum.fills == ()
    assert result.average_cash_slots == 2
    # Interest accrues from the last warm-up bar on.
    growth = config.cash_growth(result.start - timedelta(days=1), result.end)
    assert result.momentum.final_capital == pytest.approx(1_000.0 * growth)
    # The static portfolio is invested and loses.
    assert result.static.final_capital < 1_000.0


# --- comparison runs ---------------------------------------------------------------


def test_static_and_buy_and_hold_match_the_portfolio_backtest():
    assets = random_assets()
    backtest_config = BacktestConfig(fee_rate=0.001, slippage_rate=0.001, cash_rate=0.01)
    tax = TaxConfig(allowance=0.0, default_exemption=0.3)
    result = run_momentum_backtest(
        assets,
        MomentumConfig(42, 2),
        backtest_config,
        tax,
        warmup_bars=63,
        static_rebalance_bars=21,
        static_band=0.02,
    )
    static = run_always_invested(
        assets,
        PortfolioConfig(rebalance_bars=21, rebalance_tolerance=0.02, warmup_bars=63),
        backtest_config,
        tax,
    ).benchmark
    hold = run_always_invested(
        assets, PortfolioConfig(rebalance_bars=None, warmup_bars=63), backtest_config, tax
    ).benchmark
    assert result.static.equity_curve == pytest.approx(static.equity_curve)
    assert result.static.taxes_paid == pytest.approx(static.taxes_paid)
    assert result.buy_and_hold.equity_curve == pytest.approx(hold.equity_curve)
    assert len(result.buy_and_hold.fills) == 3
    lengths = {len(run.equity_curve) for run in result.runs.values()}
    assert lengths == {len(result.timestamps)}


def test_backtest_rejects_invalid_setups():
    assets = random_assets(count=200)
    with pytest.raises(ValueError, match="top_n"):
        run_momentum_backtest(assets, MomentumConfig(21, 4))
    with pytest.raises(ValueError, match="stops"):
        run_momentum_backtest(assets, MomentumConfig(21, 2), BacktestConfig(stop_loss_pct=0.1))
    with pytest.raises(ValueError, match="warmup_bars"):
        run_momentum_backtest(assets, MomentumConfig(42, 2), warmup_bars=21)
    with pytest.raises(TypeError):
        run_momentum_backtest(assets, "12M top 2")


def test_segment_metrics_of_a_steady_curve():
    result = run_momentum_backtest(
        random_assets(count=300), MomentumConfig(21, 2), BacktestConfig(), warmup_bars=21
    )
    run = result.buy_and_hold
    whole = segment_metrics(run, result.timestamps, 0, len(result.timestamps) - 1)
    assert whole.max_drawdown_pct == pytest.approx(run.max_drawdown_pct)
    with pytest.raises(ValueError):
        segment_metrics(run, result.timestamps, 5, 5)


# --- causality ------------------------------------------------------------------------


def test_decisions_ignore_later_bars():
    assets = random_assets()
    timestamps = [bar.timestamp for bar in assets["X"]]
    closes = {a: [bar.close for bar in bars] for a, bars in assets.items()}
    config = MomentumConfig(42, 2, "cash")
    full = momentum_decisions(timestamps, closes, config, 0.02)
    for k in (60, 150, 151, 300, len(timestamps) - 1):
        truncated = momentum_decisions(
            timestamps[:k], {a: values[:k] for a, values in closes.items()}, config, 0.02
        )
        assert truncated == [d for d in full if d.index < k]


@pytest.mark.parametrize("tax", [None, TaxConfig(allowance=0.0, default_exemption=0.3)])
def test_momentum_backtest_is_causal(tax):
    assets = random_assets()
    timestamps = [bar.timestamp for bar in assets["X"]]
    config = MomentumConfig(42, 2, "cash")
    backtest_config = BacktestConfig(fee_rate=0.001, slippage_rate=0.001, cash_rate=0.02)
    full = run_momentum_backtest(assets, config, backtest_config, tax, warmup_bars=63)
    warmup = full.warmup_bars
    assert full.momentum.fills
    bound_is_tight = False
    for k in (warmup + 1, 100, 151, 200, 290, 350, len(timestamps) - 1):
        changed = run_momentum_backtest(
            distort_assets_from(assets, timestamps[k]),
            config,
            backtest_config,
            tax,
            warmup_bars=63,
        )
        for name in ("momentum", "static", "buy_and_hold"):
            a, b = full.runs[name], changed.runs[name]
            assert_same_curve_prefix(name, a.equity_curve, b.equity_curve, k - warmup)
            assert_same_fills_until(name, a.fills, b.fills, timestamps[k - 1])
        if full.momentum.exposure_curve[k - 1 - warmup] > 0:
            assert full.momentum.equity_curve[k - warmup] != pytest.approx(
                changed.momentum.equity_curve[k - warmup]
            )
            bound_is_tight = True

        # Keeping bar k's open: its trades were decided by bar k - 1.
        kept = run_momentum_backtest(
            distort_assets_from(assets, timestamps[k], keep_first_open=True),
            config,
            backtest_config,
            tax,
            warmup_bars=63,
        )
        assert_same_fills_until("momentum", full.momentum.fills, kept.momentum.fills, timestamps[k])
    assert bound_is_tight


# --- study, report and CLI -------------------------------------------------------------


def test_study_covers_the_same_bars_and_bootstraps_against_static():
    from backtesting.bootstrap import BootstrapConfig

    study = run_momentum_study(
        random_assets(),
        [MomentumConfig(21, 1), MomentumConfig(42, 2)],
        BacktestConfig(cash_rate=0.01),
        TaxConfig(allowance=0.0),
        static_rebalance_bars=63,
        bootstrap_config=BootstrapConfig(samples=100, block_bars=10),
    )
    assert study["warmup_bars"] == 42
    kinds = [row["kind"] for row in study["rows"]]
    assert kinds == ["momentum", "momentum", "static", "buy_and_hold"]
    for row in study["rows"]:
        assert row["pre_tax_annual_return_pct"] >= row["annual_return_pct"] - 1e-9
        assert len(row["halves"]) == 2
        assert row["halves"][0]["end"] == row["halves"][1]["start"]
    assert set(study["bootstrap"]["results"]) == {"1M top 1 (cash)", "2M top 2 (cash)", "buy_and_hold"}
    json.dumps(study)  # plain data
    with pytest.raises(ValueError):
        run_momentum_study(random_assets(), [MomentumConfig(21, 1)] * 2)


def _snapshot(ticker, bars):
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )


def test_momentum_command_writes_a_verified_report(tmp_path, capsys):
    from backtesting.cli import main
    from backtesting.reporting import load_momentum_report

    paths = []
    for asset, bars in random_assets().items():
        path = tmp_path / f"{asset.lower()}.json"
        save_json_snapshot(_snapshot(asset, bars), path)
        paths.append(str(path))
    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(
        json.dumps(
            {
                "assets": {"X": {}, "Y": {}, "Z": {}},
                "costs": {"fee_rate": 0.002, "slippage_rate": 0.003},
            }
        )
    )
    report = tmp_path / "momentum.json"
    assert main(
        [
            "momentum",
            "--snapshots", ",".join(paths),
            "--lookback-months", "1,2",
            "--top-n", "1",
            "--costs-from", str(portfolio),
            "--cash-rate", "0.01",
            "--tax", "--tax-allowance", "0", "--tax-exemptions", "X=0.3",
            "--bootstrap-samples", "100", "--block-bars", "10",
            "--report", str(report),
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "static" in output and "buy_and_hold" in output and "Bootstrap" in output
    loaded = load_momentum_report(report)
    assert loaded["backtest_config"]["fee_rate"] == 0.002
    assert loaded["backtest_config"]["slippage_rate"] == 0.003
    assert loaded["tax_config"]["exemptions"] == {"X": 0.3}
    assert len(loaded["study"]["rows"]) == 4


def test_momentum_command_keeps_the_grid_small(tmp_path):
    from backtesting.cli import main

    path = tmp_path / "x.json"
    save_json_snapshot(_snapshot("X", random_assets()["X"]), path)
    with pytest.raises(SystemExit):
        main(
            [
                "momentum",
                "--snapshots", str(path),
                "--lookback-months", "1,2,3,4,5,6,7",
                "--top-n", "1,2",
            ]
        )


def test_momentum_is_research_only():
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "backtesting/momentum.py").read_text())
    modules = {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert modules <= {
        "__future__", "collections", "dataclasses", "datetime", "math", "typing", "backtesting"
    }
    for path in [root / "main.py", *sorted((root / "bot").rglob("*.py"))]:
        assert "momentum" not in path.read_text(), path
