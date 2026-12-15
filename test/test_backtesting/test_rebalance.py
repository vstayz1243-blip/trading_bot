import ast
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.rebalance import (
    Holdings,
    Lot,
    RebalanceRule,
    build_rebalance_plan,
)
from backtesting.taxes import GERMAN_TAX_RATE, TaxConfig

LAST = datetime(2026, 12, 9)
NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
NO_COSTS = BacktestConfig(fee_rate=0.0, slippage_rate=0.0)
WEIGHTS = {"A": 0.5, "B": 0.5}


def bars(price, count=5):
    return tuple(
        OHLCVBar(LAST - timedelta(days=count - 1 - i), price, price, price, price, 1.0)
        for i in range(count)
    )


ASSETS = {"A": bars(100.0), "B": bars(50.0)}


def holdings(a_quantity=70.0, b_quantity=60.0, cash=0.0, **kwargs):
    return Holdings(
        cash=cash,
        lots={
            "A": [Lot(a_quantity, 80.0, date(2024, 1, 10))],
            "B": [Lot(b_quantity, 50.0, date(2024, 1, 10))],
        },
        **kwargs,
    )


def test_drifted_portfolio_is_traded_back_to_target():
    # A: 7000, B: 3000 -> 70/30 against 50/50.
    plan = build_rebalance_plan(ASSETS, holdings(), WEIGHTS, backtest_config=NO_COSTS, now=NOW)

    assert plan.due and plan.equity == pytest.approx(10_000.0)
    sell, buy = plan.orders
    assert (sell.side, sell.asset, sell.quantity) == ("SELL", "A", pytest.approx(20.0))
    assert (buy.side, buy.asset, buy.notional) == ("BUY", "B", pytest.approx(2000.0))
    assert plan.cash_after == pytest.approx(0.0)
    assert plan.orders_submitted is False
    assert not plan.stale


def test_not_due_within_the_interval_and_small_drifts_are_left_alone():
    recent = holdings(last_rebalance=date(2026, 9, 1))
    plan = build_rebalance_plan(ASSETS, recent, WEIGHTS, now=NOW)
    assert not plan.due and plan.orders == ()
    assert "Not due" in plan.reason

    # 51/49: inside a 3-point band.
    balanced = holdings(a_quantity=51.0, b_quantity=98.0)
    plan = build_rebalance_plan(ASSETS, balanced, WEIGHTS, now=NOW)
    assert plan.due and plan.orders == ()
    # Band 0 trades even that.
    plan = build_rebalance_plan(ASSETS, balanced, WEIGHTS, RebalanceRule(band=0.0), now=NOW)
    assert [order.side for order in plan.orders] == ["SELL", "BUY"]


def test_sales_estimate_tax_with_fifo_allowance_and_partial_exemption():
    lots = Holdings(
        cash=0.0,
        lots={
            "A": [Lot(10.0, 60.0, date(2022, 1, 3)), Lot(60.0, 90.0, date(2024, 1, 3))],
            "B": [Lot(60.0, 50.0, date(2024, 1, 3))],
        },
        allowance_used=900.0,
    )
    tax = TaxConfig(default_exemption=0.3)

    plan = build_rebalance_plan(ASSETS, lots, WEIGHTS, backtest_config=NO_COSTS, tax_config=tax, now=NOW)

    sell = plan.orders[0]
    # FIFO: 10 at 60 and 10 at 90 -> gain 2000 - 1500 = 500, 70 % taxable = 350,
    # 100 of the allowance left -> 250 taxed.
    assert sell.estimated_tax == pytest.approx(250.0 * GERMAN_TAX_RATE)
    assert plan.estimated_tax == pytest.approx(sell.estimated_tax)
    # The buy is reduced by the tax, so nothing is borrowed.
    assert plan.orders[1].notional == pytest.approx(2000.0 - sell.estimated_tax)
    assert plan.cash_after == pytest.approx(0.0)


def test_cash_only_buys_the_underweight_assets_without_selling():
    assets = {"A": bars(100.0), "B": bars(50.0), "C": bars(10.0)}
    weights = {"A": 0.4, "B": 0.4, "C": 0.2}
    held = Holdings(
        cash=1000.0,
        lots={"A": [Lot(50.0, 100.0)], "B": [Lot(60.0, 50.0)], "C": [Lot(100.0, 10.0)]},
    )
    # Equity 10000: A 5000 (+10 pts), B 3000 (-10 pts), C 1000 (-10 pts).

    plan = build_rebalance_plan(
        assets, held, weights, RebalanceRule(sells=False), backtest_config=NO_COSTS, now=NOW
    )

    # Split in proportion to the shortfall: B and C both lack 10 points.
    assert [(o.side, o.asset) for o in plan.orders] == [("BUY", "B"), ("BUY", "C")]
    assert [o.notional for o in plan.orders] == [pytest.approx(500.0)] * 2
    assert plan.cash_after == pytest.approx(0.0)


def test_fees_and_slippage_are_included_and_never_borrow():
    costs = BacktestConfig(fee_rate=0.01, slippage_rate=0.01)

    plan = build_rebalance_plan(ASSETS, holdings(), WEIGHTS, backtest_config=costs, now=NOW)

    sell, buy = plan.orders
    assert sell.price == pytest.approx(99.0)
    assert buy.price == pytest.approx(50.5)
    assert buy.notional + buy.fee <= sell.notional - sell.fee + 1e-9
    assert plan.cash_after >= -1e-9


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        build_rebalance_plan(ASSETS, holdings(), {"A": 1.0}, now=NOW)
    with pytest.raises(ValueError):
        build_rebalance_plan(
            ASSETS, Holdings(cash=0.0, lots={"Z": [Lot(1.0, 1.0)]}), WEIGHTS, now=NOW
        )
    with pytest.raises(ValueError):
        Lot(0.0, 10.0)
    with pytest.raises(ValueError):
        Holdings(cash=-1.0)
    with pytest.raises(ValueError):
        RebalanceRule(band=1.5)
    plan = build_rebalance_plan(ASSETS, holdings(), WEIGHTS, now=NOW + timedelta(days=30))
    assert plan.stale


def test_module_does_not_import_broker_or_execution_code():
    tree = ast.parse(Path("backtesting/rebalance.py").read_text())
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
        "__future__", "collections", "dataclasses", "datetime", "json", "pathlib", "backtesting"
    }


def test_rebalance_command_reads_holdings_and_writes_a_verified_report(tmp_path, capsys):
    import json

    from backtesting.cli import main
    from backtesting.reporting import load_rebalance_report
    from backtesting.snapshots import (
        HistoricalDataMetadata,
        HistoricalDataSnapshot,
        save_json_snapshot,
    )

    paths = []
    for asset, asset_bars in ASSETS.items():
        snapshot = HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker=asset,
                interval="1d",
                source="local-fixture",
                captured_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
                prices_adjusted=True,
            ),
            bars=asset_bars,
        )
        paths.append(str(save_json_snapshot(snapshot, tmp_path / f"{asset}.json")))
    held = tmp_path / "holdings.json"
    held.write_text(json.dumps({
        "cash": 0,
        "allowance_used": 1000,
        "lots": {
            "a": [{"quantity": 70, "unit_cost": 80.0, "bought": "2024-01-10"}],
            "B": [{"quantity": 60, "unit_cost": 50.0}],
        },
    }))
    out = tmp_path / "plan.json"

    assert main([
        "rebalance", "--snapshots", ",".join(paths), "--holdings-file", str(held),
        "--tax", "--tax-exemption", "0.3", "--report", str(out),
    ]) == 0

    printed = capsys.readouterr().out
    assert "SELL A" in printed and "NOT submitted" in printed
    report = load_rebalance_report(out)
    assert report["orders_submitted"] is False
    assert report["orders"][0]["side"] == "SELL"
    # 20 sold at ~100 against a cost of 80 -> about 400 gain, 70 % taxable.
    assert report["orders"][0]["estimated_tax"] > 0.7 * 380 * GERMAN_TAX_RATE

    held.write_text("{not json")
    with pytest.raises(SystemExit):
        main(["rebalance", "--snapshots", ",".join(paths), "--holdings-file", str(held)])


def test_a_deposit_buys_underweight_assets_even_when_not_due():
    # 7000 A, 3000 B; a deposit of 1000 lifts the equity to 11000.
    recent = holdings(last_rebalance=date(2026, 9, 1))

    plan = build_rebalance_plan(
        ASSETS, recent, WEIGHTS, backtest_config=NO_COSTS, now=NOW, contribution=1000.0
    )

    assert not plan.due and "deposit" in plan.reason
    assert [(o.side, o.asset, o.notional) for o in plan.orders] == [
        ("BUY", "B", pytest.approx(1000.0))
    ]
    assert plan.contribution == 1000.0 and plan.cash == 0.0
    assert plan.equity == pytest.approx(11_000.0)
    assert plan.cash_after == pytest.approx(0.0)
    with pytest.raises(ValueError):
        build_rebalance_plan(ASSETS, recent, WEIGHTS, now=NOW, contribution=-5.0)


def test_a_loss_sale_refunds_tax_already_paid_this_year():
    # A was bought at 150 and is worth 100: selling 20 realises a 1,000 loss.
    lots = Holdings(
        cash=0.0,
        lots={"A": [Lot(70.0, 150.0)], "B": [Lot(60.0, 50.0)]},
        allowance_used=1000.0,
        taxed_income=2000.0,
    )
    tax = TaxConfig()

    plan = build_rebalance_plan(ASSETS, lots, WEIGHTS, backtest_config=NO_COSTS, tax_config=tax, now=NOW)

    sell = plan.orders[0]
    assert sell.side == "SELL"
    assert sell.estimated_tax == pytest.approx(-1000.0 * GERMAN_TAX_RATE)
    # Without income taxed earlier this year there is nothing to refund.
    plain = Holdings(cash=0.0, lots=lots.lots, allowance_used=1000.0)
    plan = build_rebalance_plan(ASSETS, plain, WEIGHTS, backtest_config=NO_COSTS, tax_config=tax, now=NOW)
    assert plan.orders[0].estimated_tax == pytest.approx(0.0)


# --- Tax-aware mode (rule.hard_band) -----------------------------------------


def test_tax_aware_mode_uses_cash_first_and_does_not_sell_inside_the_hard_band():
    # A 5600 (+6 pts), B 4000 (-10 pts), cash 400 -> equity 10000.
    held = holdings(a_quantity=56.0, b_quantity=80.0, cash=400.0)

    plain = build_rebalance_plan(ASSETS, held, WEIGHTS, backtest_config=NO_COSTS, now=NOW)
    assert [(o.side, o.asset) for o in plain.orders] == [("SELL", "A"), ("BUY", "B")]
    assert plain.orders[0].notional == pytest.approx(600.0)

    rule = RebalanceRule(band=0.03, hard_band=0.08)
    plan = build_rebalance_plan(ASSETS, held, WEIGHTS, rule, backtest_config=NO_COSTS, now=NOW)

    # The cash lifts B to 4400 (-6 pts); A stays at +6 pts < 8: nothing is sold.
    (buy,) = plan.orders
    assert (buy.side, buy.asset, buy.notional) == ("BUY", "B", pytest.approx(400.0))
    assert plan.estimated_tax == 0.0
    assert plan.cash_after == pytest.approx(0.0)
    assert "tax-aware" in plan.reason and "nothing is sold" in plan.reason


def tax_lots(**kwargs):
    # A 7500 (+25 pts), B 2500 (-25 pts), no cash.
    return Holdings(
        cash=0.0,
        lots={
            "A": [Lot(10.0, 60.0, date(2022, 1, 3)), Lot(65.0, 90.0, date(2024, 1, 3))],
            "B": [Lot(50.0, 50.0, date(2024, 1, 3))],
        },
        allowance_used=900.0,
        **kwargs,
    )


def test_tax_aware_mode_sells_beyond_the_hard_band_with_fifo_exemption_and_allowance():
    tax = TaxConfig(default_exemption=0.3)

    plan = build_rebalance_plan(
        ASSETS, tax_lots(tax_year=2026), WEIGHTS, RebalanceRule(hard_band=0.10),
        backtest_config=NO_COSTS, tax_config=tax, now=NOW,
    )

    sell, buy = plan.orders
    # 25 A sold FIFO: 10 at 60 + 15 at 90 = 1950 cost, 2500 proceeds, gain 550,
    # 70 % taxable = 385; 100 allowance left -> 285 taxed.
    assert (sell.side, sell.asset, sell.quantity) == ("SELL", "A", pytest.approx(25.0))
    assert sell.realised_gain == pytest.approx(385.0)
    assert sell.estimated_tax == pytest.approx(285.0 * GERMAN_TAX_RATE)
    assert plan.estimated_tax == pytest.approx(75.16875)
    assert (buy.side, buy.asset) == ("BUY", "B")
    assert buy.notional == pytest.approx(2500.0 - 75.16875)
    assert plan.cash_after == pytest.approx(0.0)
    assert plan.allowance_used == pytest.approx(900.0)
    assert plan.allowance_left == pytest.approx(0.0)


def test_the_allowance_of_an_earlier_tax_year_is_not_counted():
    tax = TaxConfig(default_exemption=0.3)

    plan = build_rebalance_plan(
        ASSETS, tax_lots(taxed_income=50.0, tax_year=2025), WEIGHTS,
        RebalanceRule(hard_band=0.10), backtest_config=NO_COSTS, tax_config=tax, now=NOW,
    )

    # 2026 starts with the full 1000: the taxable 385 is free.
    assert plan.estimated_tax == 0.0
    assert plan.allowance_used == 0.0
    assert plan.allowance_left == pytest.approx(615.0)


@pytest.mark.parametrize(
    ("a_cost", "b_cost", "first", "second"),
    [
        (50.0, 95.0, "B", "A"),  # B gains 5 % per euro, A 50 %: B first.
        (120.0, 95.0, "A", "B"),  # A would realise a loss: A first.
    ],
)
def test_tax_aware_funding_sells_the_lowest_gain_per_euro_first(a_cost, b_cost, first, second):
    assets = {name: bars(100.0) for name in "ABCD"}
    weights = {name: 0.25 for name in "ABCD"}
    # A, B 3500 (+10 pts), C 1000 (-15 pts), D 2000 (-5 pts); equity 10000.
    held = Holdings(
        cash=0.0,
        lots={
            "A": [Lot(35.0, a_cost)],
            "B": [Lot(35.0, b_cost)],
            "C": [Lot(10.0, 100.0)],
            "D": [Lot(20.0, 100.0)],
        },
    )

    plan = build_rebalance_plan(
        assets, held, weights, RebalanceRule(band=0.03, hard_band=0.12),
        backtest_config=NO_COSTS, now=NOW,
    )

    # Only C is outside the hard band and needs 1500: the cheaper asset gives
    # its whole excess (1000), the other one only the remaining 500. D, inside
    # the hard band, is not funded by sales.
    sells = [o for o in plan.orders if o.side == "SELL"]
    buys = [o for o in plan.orders if o.side == "BUY"]
    assert [(o.asset, o.notional) for o in sells] == [
        (first, pytest.approx(1000.0)),
        (second, pytest.approx(500.0)),
    ]
    costs = {"A": a_cost, "B": b_cost}
    assert sells[0].realised_gain == pytest.approx(10 * (100.0 - costs[first]))
    assert sells[1].realised_gain == pytest.approx(5 * (100.0 - costs[second]))
    assert [(o.asset, o.notional) for o in buys] == [("C", pytest.approx(1500.0))]
    assert plan.cash_after == pytest.approx(0.0)


def test_tax_aware_funding_grosses_up_for_the_tax():
    assets = {name: bars(100.0) for name in "ABC"}
    weights = {"A": 0.3, "B": 0.3, "C": 0.4}
    # A 3500 (+5 pts), B 3500 (+5), C 3000 (-10); no allowance.
    held = Holdings(
        cash=0.0,
        lots={"A": [Lot(35.0, 50.0)], "B": [Lot(35.0, 50.0)], "C": [Lot(30.0, 100.0)]},
    )
    tax = TaxConfig(rate=0.25, allowance=0.0)

    plan = build_rebalance_plan(
        assets, held, weights, RebalanceRule(hard_band=0.08),
        backtest_config=NO_COSTS, tax_config=tax, now=NOW,
    )

    # C needs 1000. A (first by name at equal gain) yields 0.875 net per euro
    # (50 % gain taxed at 25 %): it gives its whole 500 excess, tax 62.50.
    # B then sells 562.50 / 0.875 = 642.86, capped at its excess of 500.
    a, b, c = plan.orders
    assert (a.asset, a.notional, a.estimated_tax) == ("A", pytest.approx(500.0), pytest.approx(62.5))
    assert (b.asset, b.notional, b.estimated_tax) == ("B", pytest.approx(500.0), pytest.approx(62.5))
    assert (c.side, c.asset, c.notional) == ("BUY", "C", pytest.approx(875.0))
    assert plan.estimated_tax == pytest.approx(125.0)
    assert plan.allowance_left == 0.0


def test_tax_aware_mode_needs_a_hard_band_not_below_the_band():
    with pytest.raises(ValueError):
        RebalanceRule(band=0.05, hard_band=0.03)
    with pytest.raises(ValueError):
        RebalanceRule(hard_band=1.0)
    with pytest.raises(TypeError):
        Holdings(cash=0.0, tax_year="2026")
    assert RebalanceRule(band=0.03, hard_band=0.03).hard_band == 0.03


# --- Deposits: most underweight first, minimum order size ----------------------

THREE = {name: bars(100.0) for name in "ABC"}
THREE_WEIGHTS = {"A": 0.4, "B": 0.3, "C": 0.3}


def three_holdings():
    # A 5000 (+10 pts), B 2000 (-10 pts), C 2500 (-5 pts); not due.
    return Holdings(
        cash=0.0,
        lots={"A": [Lot(50.0, 100.0)], "B": [Lot(20.0, 100.0)], "C": [Lot(25.0, 100.0)]},
        last_rebalance=date(2026, 10, 1),
    )


@pytest.mark.parametrize(
    ("quantities", "deposit", "expected"),
    [
        # 5000/2000/2500 + 500 = 10000: B lacks 1000, C 500. The 500 only
        # bring B down to C's shortfall, so all of it goes to B.
        ((50.0, 20.0, 25.0), 500.0, {"B": 500.0}),
        # 5000/2000/2200 + 800 = 10000: B lacks 1000, C 800. 200 bring B to
        # 800 short, the other 600 are shared: both end 500 short.
        ((50.0, 20.0, 22.0), 800.0, {"B": 500.0, "C": 300.0}),
        # 4000/2000/2500 + 2000 = 10500: the deposit covers every shortfall.
        ((40.0, 20.0, 25.0), 2000.0, {"A": 200.0, "B": 1150.0, "C": 650.0}),
    ],
)
def test_a_deposit_goes_to_the_most_underweight_assets_first(quantities, deposit, expected):
    held = Holdings(
        cash=0.0,
        lots={asset: [Lot(q, 100.0)] for asset, q in zip("ABC", quantities)},
        last_rebalance=date(2026, 10, 1),
    )
    rule = RebalanceRule(buys="most_underweight", min_order=25.0)

    plan = build_rebalance_plan(
        THREE, held, THREE_WEIGHTS, rule, backtest_config=NO_COSTS, now=NOW, contribution=deposit
    )

    assert not plan.due and plan.contribution == deposit
    bought = {o.asset: o.notional for o in plan.orders if o.side == "BUY"}
    assert len(bought) == len(plan.orders)
    assert bought == {asset: pytest.approx(amount) for asset, amount in expected.items()}
    assert plan.cash_after == pytest.approx(deposit - sum(expected.values()))


def test_proportional_split_and_minimum_order_size():
    held = three_holdings()
    # Equity 9500 + 60 = 9560: B lacks 868, C 368 (in proportion 2.36 : 1).
    proportional = build_rebalance_plan(
        THREE, held, THREE_WEIGHTS, RebalanceRule(min_order=25.0),
        backtest_config=NO_COSTS, now=NOW, contribution=60.0,
    )
    # B gets 60 * 868 / 1236 = 42.14, C 17.86 < 25: skipped, its cash stays.
    (buy,) = proportional.orders
    assert (buy.asset, buy.notional) == ("B", pytest.approx(60.0 * 868.0 / 1236.0))
    assert proportional.cash_after == pytest.approx(60.0 * 368.0 / 1236.0)

    # A deposit below the minimum buys nothing at all.
    tiny = build_rebalance_plan(
        THREE, held, THREE_WEIGHTS, RebalanceRule(min_order=25.0, buys="most_underweight"),
        backtest_config=NO_COSTS, now=NOW, contribution=20.0,
    )
    assert tiny.orders == () and tiny.cash_after == pytest.approx(20.0)

    with pytest.raises(ValueError):
        RebalanceRule(min_order=0.0)
    with pytest.raises(ValueError):
        RebalanceRule(buys="random")
