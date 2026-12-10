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
