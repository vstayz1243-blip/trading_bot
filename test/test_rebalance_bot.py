import ast
import asyncio
import json
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backtesting.rebalance import AssetRow, PlannedOrder, RebalancePlan, RebalanceRule
from bot.rebalance_bot import RebalanceBot, apply_risk_limits, next_run
from bot.run_guard import NullNotifier
from config.risk_limits import RiskLimits

LIMITS = RiskLimits(max_order_value=500.0, max_position_value=1000.0)


def plan_with(orders, values=None, cash=0.0):
    values = values or {}
    rows = tuple(
        AssetRow(asset, 0.0, 10.0, value, 0.0, 0.5, 0.0, 0.0)
        for asset, value in values.items()
    )
    return RebalancePlan(
        as_of=datetime(2026, 12, 9),
        equity=10_000.0,
        cash=cash,
        due=True,
        reason="Due",
        rule=RebalanceRule(),
        rows=rows,
        orders=tuple(orders),
        estimated_tax=0.0,
        cash_after=0.0,
        stale=False,
    )


def order(side, asset, notional, price=10.0):
    return PlannedOrder(side, asset, notional / price, price, notional, 0.0, 0.0)


def test_orders_are_cut_to_the_central_risk_limits():
    plan = plan_with(
        [
            order("SELL", "A", 300.0),
            order("SELL", "B", 2000.0),
            order("BUY", "C", 400.0),
            order("BUY", "D", 400.0),
            order("BUY", "E", 400.0),
        ],
        values={"A": 0.0, "B": 0.0, "C": 0.0, "D": 800.0, "E": 1000.0},
    )

    ok, sell, buy, near_cap, full = apply_risk_limits(plan, LIMITS)

    assert (ok.status, ok.quantity) == ("OK", 30.0)
    assert (sell.status, sell.notional) == ("LIMITED", 500.0)
    assert buy.status == "OK"
    # D holds 800: only 200 more fit under max_position_value.
    assert (near_cap.status, near_cap.notional) == ("LIMITED", pytest.approx(200.0))
    assert "max_position_value" in near_cap.reason
    assert full.status == "BLOCKED" and full.quantity == 0.0
    for checked in (ok, sell, buy, near_cap, full):
        assert checked.notional <= LIMITS.max_order_value + 1e-9


def test_next_run_is_the_next_weekday_after_now():
    friday_evening = datetime(2026, 12, 11, 23, 0)
    assert next_run(friday_evening, time(22, 30)) == datetime(2026, 12, 14, 22, 30)
    thursday_noon = datetime(2026, 12, 10, 12, 0)
    assert next_run(thursday_noon, time(22, 30)) == datetime(2026, 12, 10, 22, 30)


def write_portfolio(tmp_path):
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps({
        "name": "bot test",
        "assets": {"A": {"weight": 0.5}, "B": {"weight": 0.5}},
        "report_dir": str(tmp_path / "reports"),
        "holdings_file": str(tmp_path / "holdings.json"),
    }))
    return path


def test_run_once_writes_a_dry_run_journal_and_sends_nothing(tmp_path):
    plan = plan_with([order("BUY", "A", 2000.0)], values={"A": 0.0, "B": 0.0}, cash=2000.0)
    seen = []

    def fake_refresh(portfolio):
        seen.append(portfolio.name)
        return tmp_path / "plan.json", plan

    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=fake_refresh,
        limits=LIMITS,
        clock=lambda: datetime(2026, 12, 9, 22, 30, tzinfo=timezone.utc),
    )

    path = bot.run_once()

    journal = json.loads(path.read_text())
    assert seen == ["bot test"]
    assert path == tmp_path / "reports" / "dry-run-2026-12-09.json"
    assert journal["dry_run"] is True and journal["orders_submitted"] is False
    assert journal["orders"][0]["status"] == "LIMITED"
    assert journal["orders"][0]["notional"] == pytest.approx(500.0)


def test_the_bot_refuses_to_run_without_dry_run(tmp_path):
    calls = []
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: calls.append(portfolio),
        settings=SimpleNamespace(dry_run=False),
    )

    with pytest.raises(RuntimeError, match="Dry-Run"):
        bot.run_once()
    with pytest.raises(RuntimeError, match="Dry-Run"):
        asyncio.run(bot.run())
    assert calls == []


def test_the_loop_waits_for_the_run_time_and_survives_a_failed_run(tmp_path):
    waits = []
    runs = []

    async def fake_sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            raise asyncio.CancelledError

    def failing_refresh(portfolio):
        runs.append(portfolio)
        raise ValueError("no data")

    bot = RebalanceBot(
        write_portfolio(tmp_path),
        run_at=time(22, 30),
        refresh=failing_refresh,
        clock=lambda: datetime(2026, 12, 10, 22, 0),
        sleep=fake_sleep,
        notifier=NullNotifier(),  # no real macOS notification from a test
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bot.run())
    assert waits[:2] == [timedelta(minutes=30).total_seconds()] * 2
    assert len(runs) == 2


def test_bot_module_does_not_import_broker_or_execution_code():
    tree = ast.parse(Path("bot/rebalance_bot.py").read_text())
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
    assert not modules & {"client", "execution", "agents", "services", "strategy"}


def test_main_defaults_to_the_rebalancing_bot():
    from main import build_parser

    args = build_parser().parse_args([])
    assert (args.mode, args.portfolio, args.run_at) == ("rebalance", "portfolio.json", time(22, 30))
    assert build_parser().parse_args(["--mode", "llm"]).mode == "llm"


def test_llm_mode_warns_that_it_is_experimental(monkeypatch, caplog):
    import asyncio
    import logging
    import sys
    import types

    import main

    started = []

    class FakeTradingBot:
        def __init__(self, **kwargs):
            started.append(kwargs["ticker"])

        async def run(self):
            return None

    fake = types.ModuleType("bot.trading_bot")
    fake.TradingBot = FakeTradingBot
    monkeypatch.setitem(sys.modules, "bot.trading_bot", fake)

    with caplog.at_level(logging.WARNING, logger="main"):
        asyncio.run(main.main(["--mode", "llm", "--ticker", "X_EQ"]))

    assert started == ["X_EQ"]
    assert "Experimenteller Modus" in caplog.text


def test_buys_shrink_to_the_cash_that_limited_sales_free():
    # The plan sells 2,000 of A to buy 900 each of B and C, with no cash.
    plan = plan_with(
        [order("SELL", "A", 2000.0), order("BUY", "B", 450.0), order("BUY", "C", 450.0)],
        values={"A": 5000.0, "B": 0.0, "C": 0.0},
    )

    sell, buy_b, buy_c = apply_risk_limits(plan, LIMITS)

    assert sell.notional == pytest.approx(500.0)
    assert buy_b.status == buy_c.status == "LIMITED"
    assert "cash after limited sales" in buy_b.reason
    assert buy_b.notional + buy_c.notional <= 500.0 + 1e-9
    assert buy_b.notional == pytest.approx(250.0, abs=1e-4)


def test_ok_quantities_are_rounded_to_the_precision():
    plan = plan_with([order("BUY", "A", 100.0, price=3.0)], values={"A": 0.0}, cash=1000.0)

    (checked,) = apply_risk_limits(plan, RiskLimits(quantity_precision=2))

    assert checked.status == "OK"
    assert checked.quantity == 33.33
