import ast
import asyncio
import json
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backtesting.rebalance import AssetRow, PlannedOrder, RebalancePlan, RebalanceRule
from bot.rebalance_bot import (
    RebalanceBot,
    apply_risk_limits,
    cash_after_limits,
    next_run,
    prices_provisional,
)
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


# Portfolio limits (20 % of the depot per order, target + 5 pp per position,
# capped at 2,500 / 5,000 EUR), used by default by the rebalancing bot.

from config.risk_limits import PORTFOLIO_RISK_LIMITS, RISK_LIMITS, PortfolioRiskLimits


def portfolio_plan(equity, orders, values, target=1 / 6, stale=False, cash=None):
    rows = tuple(
        AssetRow(asset, 0.0, 10.0, value, 0.0, target, 0.0, 0.0)
        for asset, value in values.items()
    )
    return RebalancePlan(
        as_of=datetime(2026, 12, 14),
        equity=equity,
        cash=equity - sum(values.values()) if cash is None else cash,
        due=True,
        reason="Due",
        rule=RebalanceRule(),
        rows=rows,
        orders=tuple(orders),
        estimated_tax=0.0,
        cash_after=0.0,
        stale=stale,
    )


def test_the_bot_uses_the_portfolio_limits_by_default():
    import inspect

    default = inspect.signature(RebalanceBot.__init__).parameters["limits"].default
    assert default is PORTFOLIO_RISK_LIMITS
    assert inspect.signature(apply_risk_limits).parameters["limits"].default is PORTFOLIO_RISK_LIMITS


def test_todays_all_cash_depot_is_rebalanced_in_one_run():
    # Journal of 2026-12-14: 4,940.92 EUR cash, six targets of about 823 EUR.
    assets = ["A", "B", "C", "D", "E", "F"]
    plan = portfolio_plan(
        4940.92,
        [order("BUY", asset, 823.65 if asset < "E" else 823.16) for asset in assets],
        {asset: 0.0 for asset in assets},
    )

    checked = apply_risk_limits(plan)

    assert {c.status for c in checked} == {"OK"}
    assert all(c.order_cap == pytest.approx(988.184) for c in checked)
    assert all(c.position_cap == pytest.approx(4940.92 * (1 / 6 + 0.05)) for c in checked)


@pytest.mark.parametrize(
    ("equity", "planned", "expected"),
    [
        (5_000.0, 1_500.0, 1_000.0),  # 20 % of 5,000
        (15_000.0, 3_000.0, 2_500.0),  # 20 % = 3,000, capped at 2,500
        (50_000.0, 8_000.0, 2_500.0),  # capped at 2,500
    ],
)
def test_orders_are_cut_to_twenty_percent_of_the_depot_up_to_the_cap(equity, planned, expected):
    plan = portfolio_plan(
        equity,
        [order("SELL", "A", planned), order("BUY", "B", planned)],
        {"A": planned * 2, "B": 0.0},
        target=0.5,
    )

    sell, buy = apply_risk_limits(plan)

    assert (sell.status, sell.notional) == ("LIMITED", pytest.approx(expected))
    assert (buy.status, buy.notional) == ("LIMITED", pytest.approx(expected))
    assert f"max_order_value {expected:g}" in buy.reason


def test_a_buy_may_not_lift_a_position_above_target_plus_five_points():
    # 10,000 depot, target 1/6: the position may reach 2,166.67 EUR.
    plan = portfolio_plan(10_000.0, [order("BUY", "A", 1_000.0)], {"A": 1_800.0})

    (buy,) = apply_risk_limits(plan)

    assert buy.status == "LIMITED"
    assert buy.notional == pytest.approx(10_000.0 * (1 / 6 + 0.05) - 1_800.0, abs=1e-3)
    assert "max_position_value" in buy.reason


def test_the_position_cap_stops_at_five_thousand_eur():
    plan = portfolio_plan(100_000.0, [order("BUY", "A", 2_000.0)], {"A": 4_000.0})

    (buy,) = apply_risk_limits(plan)

    assert buy.position_cap == 5_000.0
    assert buy.notional == pytest.approx(1_000.0)


@pytest.mark.parametrize(
    ("equity", "stale", "why"),
    [
        (10_000.0, True, "stale prices"),
        (float("nan"), False, "depot value unknown"),
        (0.0, False, "depot value unknown"),
        (-5.0, False, "depot value unknown"),
    ],
)
def test_portfolio_limits_fail_closed(equity, stale, why):
    plan = portfolio_plan(
        equity,
        [order("SELL", "A", 100.0), order("BUY", "B", 100.0)],
        {"A": 1_000.0, "B": 0.0},
        stale=stale,
        cash=1_000.0,
    )

    checked = apply_risk_limits(plan)

    assert all(c.status == "BLOCKED" and c.quantity == 0.0 for c in checked)
    assert all(why in c.reason for c in checked)


def test_fixed_limits_still_work_as_before_and_ignore_the_depot_value():
    plan = portfolio_plan(1e9, [order("BUY", "A", 5_000.0)], {"A": 0.0}, target=1.0)

    (buy,) = apply_risk_limits(plan, RISK_LIMITS)

    assert RISK_LIMITS.max_order_value == 500.0
    assert RISK_LIMITS.max_position_value == 1000.0
    assert buy.notional == pytest.approx(500.0)
    assert buy.order_cap == 500.0 and buy.position_cap == 1000.0


def test_no_order_exceeds_its_caps_or_the_cash(tmp_path):
    import random

    rng = random.Random(7)
    for _ in range(200):
        equity = rng.uniform(1_000.0, 200_000.0)
        values = {asset: rng.uniform(0.0, equity / 4) for asset in "ABCD"}
        cash = max(equity - sum(values.values()), 0.0)
        orders = [
            order(rng.choice(["BUY", "SELL"]), asset, rng.uniform(1.0, equity / 2))
            for asset in "ABCD"
        ]
        plan = portfolio_plan(equity, orders, values, target=0.25, cash=cash)
        checked = apply_risk_limits(plan)
        order_cap = PORTFOLIO_RISK_LIMITS.order_cap(equity)
        spend = 0.0
        freed = 0.0
        for c in checked:
            assert c.notional <= min(c.planned_notional, order_cap) + 1e-6
            if c.side == "BUY":
                if c.notional > 0:
                    assert values[c.asset] + c.notional <= c.position_cap + 1e-6
                spend += c.notional
            else:
                freed += c.notional
        assert spend <= cash + freed + 1e-6


def test_the_journal_records_the_limits_that_applied(tmp_path):
    plan = portfolio_plan(
        4_000.0, [order("BUY", "A", 2_000.0)], {"A": 0.0, "B": 0.0}, target=0.5
    )
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: (tmp_path / "plan.json", plan),
        clock=lambda: datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc),
    )

    journal = json.loads(bot.run_once().read_text())

    assert journal["dry_run"] is True and journal["orders_submitted"] is False
    limits = journal["risk_limits"]
    assert limits["type"] == "portfolio"
    assert (limits["max_order_pct"], limits["max_position_over_target"]) == (0.2, 0.05)
    assert limits["order_cap"] == pytest.approx(800.0)
    assert limits["position_caps"]["A"] == pytest.approx(2_200.0)
    assert limits["blocked"] is None
    row, added = journal["orders"]
    assert (row["status"], row["notional"]) == ("LIMITED", pytest.approx(800.0))
    assert row["order_cap"] == pytest.approx(800.0)
    assert row["position_cap"] == pytest.approx(2_200.0)
    # The 1,200 the cap left over buy the underweight B, again up to the cap.
    assert (added["asset"], added["status"], added["planned_notional"]) == ("B", "OK", 0.0)
    assert added["notional"] == pytest.approx(800.0)
    assert added["reason"] == "added: cash left after limits"
    assert journal["cash_after_checked"] == pytest.approx(2_400.0)


def test_the_bot_still_refuses_without_dry_run_with_portfolio_limits(tmp_path):
    calls = []
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: calls.append(portfolio),
        limits=PortfolioRiskLimits(),
        settings=SimpleNamespace(dry_run=False),
    )

    with pytest.raises(RuntimeError, match="Dry-Run"):
        bot.run_once()
    assert calls == []


def test_the_bot_rejects_unknown_limit_objects(tmp_path):
    with pytest.raises(TypeError):
        RebalanceBot(write_portfolio(tmp_path), limits=SimpleNamespace(max_order_value=1e9))


def test_the_journal_records_the_estimated_tax_per_order(tmp_path):
    sell = PlannedOrder("SELL", "A", 100.0, 10.0, 1000.0, 0.0, 20.0, 100.0)
    plan = replace(
        plan_with([sell], values={"A": 1000.0, "B": 0.0}),
        estimated_tax=20.0,
        rule=RebalanceRule(hard_band=0.05),
        allowance_used=900.0,
        allowance_left=0.0,
    )
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: (tmp_path / "plan.json", plan),
        limits=LIMITS,
        clock=lambda: datetime(2026, 12, 9, 22, 30, tzinfo=timezone.utc),
    )

    journal = json.loads(bot.run_once().read_text())

    # The sale is cut from 1000 to 500: half of its tax and gain remain.
    (row,) = journal["orders"]
    assert (row["status"], row["notional"]) == ("LIMITED", pytest.approx(500.0))
    assert row["estimated_tax"] == pytest.approx(10.0)
    assert row["realised_gain"] == pytest.approx(50.0)
    assert journal["estimated_tax"] == 20.0  # the plan's total, as before
    assert journal["estimated_tax_checked"] == pytest.approx(10.0)
    assert journal["tax"] == {
        "tax_aware": True,
        "hard_band": 0.05,
        "allowance_used": 900.0,
        "allowance_left": 0.0,
    }


# --- Deposits (only assumed) ----------------------------------------------------


def deposit_portfolio(tmp_path, deposit):
    path = write_portfolio(tmp_path)
    data = json.loads(path.read_text())
    data["deposit"] = deposit
    data["rule"] = {"buys": "most_underweight", "min_order": 25, "every_days": 365}
    path.write_text(json.dumps(data))
    return path


def write_journal(tmp_path, generated_at, scheduled, every="monthly", on=None):
    reports = tmp_path / "reports"
    reports.mkdir(exist_ok=True)
    name = f"dry-run-{generated_at[:10]}.json"
    (reports / name).write_text(json.dumps({
        "generated_at": generated_at,
        "deposit": {"scheduled": scheduled, "every": every, "on": on},
    }))


def test_a_monthly_deposit_is_assumed_once_per_month(tmp_path):
    from datetime import date

    from backtesting.portfolio_file import load_portfolio_file
    from bot.rebalance_bot import scheduled_deposit

    portfolio = load_portfolio_file(
        deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 3})
    )

    assert scheduled_deposit(portfolio, date(2026, 12, 2)) == 0.0  # before the day
    assert scheduled_deposit(portfolio, date(2026, 12, 3)) == 500.0
    # A run on the 3rd assumed it: not again on the 4th, but again on a rerun
    # of the 3rd (it overwrites that journal) and again in January.
    write_journal(tmp_path, "2026-12-03T22:30:00+00:00", 500.0)
    assert scheduled_deposit(portfolio, date(2026, 12, 4)) == 0.0
    assert scheduled_deposit(portfolio, date(2026, 12, 3)) == 500.0
    assert scheduled_deposit(portfolio, date(2027, 1, 4)) == 500.0
    # A journal from November does not count for December.
    other = tmp_path / "other"
    other.mkdir()
    portfolio = load_portfolio_file(
        deposit_portfolio(other, {"amount": 500, "every": "monthly", "day": 3})
    )
    write_journal(other, "2026-11-30T22:30:00+00:00", 500.0)
    (other / "reports" / "dry-run-broken.json").write_text("{not json")
    assert scheduled_deposit(portfolio, date(2026, 12, 7)) == 500.0


def test_a_single_deposit_is_assumed_once(tmp_path):
    from datetime import date

    from backtesting.portfolio_file import load_portfolio_file
    from bot.rebalance_bot import scheduled_deposit

    portfolio = load_portfolio_file(
        deposit_portfolio(tmp_path, {"amount": 1000, "every": "once", "on": "2026-12-15"})
    )

    assert scheduled_deposit(portfolio, date(2026, 12, 14)) == 0.0
    assert scheduled_deposit(portfolio, date(2026, 12, 16)) == 1000.0
    write_journal(tmp_path, "2026-12-16T22:30:00+00:00", 1000.0, every="once", on="2026-12-15")
    assert scheduled_deposit(portfolio, date(2026, 12, 17)) == 0.0
    assert scheduled_deposit(portfolio, date(2027, 3, 1)) == 0.0


def test_run_once_plans_the_deposit_within_the_limits_and_marks_it_assumed(tmp_path):
    from datetime import date

    from backtesting.models import BacktestConfig, OHLCVBar
    from backtesting.rebalance import Holdings, Lot, build_rebalance_plan
    from config.risk_limits import PORTFOLIO_RISK_LIMITS

    close = datetime(2026, 12, 14)
    bars = tuple(
        OHLCVBar(close - timedelta(days=4 - i), 100.0, 100.0, 100.0, 100.0, 1.0)
        for i in range(5)
    )
    # A 5500, B 4000, not due: the deposit has to go to B.
    held = Holdings(
        cash=0.0,
        lots={"A": [Lot(55.0, 100.0)], "B": [Lot(40.0, 100.0)]},
        last_rebalance=date(2026, 10, 1),
    )
    calls = []

    def refresh(portfolio, contribution=0.0):
        calls.append(contribution)
        plan = build_rebalance_plan(
            {"A": bars, "B": bars}, held, portfolio.weights, portfolio.rule,
            BacktestConfig(fee_rate=0.0, slippage_rate=0.0),
            now=datetime(2026, 12, 14, 23, tzinfo=timezone.utc),
            contribution=contribution,
        )
        return tmp_path / "plan.json", plan

    bot = RebalanceBot(
        deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 1}),
        refresh=refresh,
        limits=PORTFOLIO_RISK_LIMITS,
        clock=lambda: datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc),
        deposit=20.0,
    )

    journal = json.loads(bot.run_once().read_text())

    # 500 scheduled + 20 one-off; equity 10020, B lacks 1010: all 520 to B.
    assert calls == [520.0]
    assert journal["deposit"] == {
        "amount": 520.0,
        "scheduled": 500.0,
        "one_off": 20.0,
        "every": "monthly",
        "on": None,
        "arrived": 0.0,
        "assumed": True,
        "note": journal["deposit"]["note"],
    }
    assert "kein Geld bewegt" in journal["deposit"]["note"]
    assert journal["orders_submitted"] is False and journal["dry_run"] is True
    (row,) = journal["orders"]
    assert (row["side"], row["asset"], row["status"]) == ("BUY", "B", "OK")
    assert row["notional"] == pytest.approx(520.0)
    assert row["notional"] <= journal["risk_limits"]["order_cap"]
    assert journal["cash_after"] == pytest.approx(0.0)

    # The next day the monthly deposit is not assumed again.
    later = RebalanceBot(
        deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 1}),
        refresh=lambda portfolio: (tmp_path / "plan.json", plan_with([], {"A": 0.0})),
        clock=lambda: datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc),
    )
    journal = json.loads(later.run_once().read_text())
    assert journal["deposit"]["assumed"] is False and journal["deposit"]["scheduled"] == 0.0


def test_a_negative_one_off_deposit_is_rejected(tmp_path):
    for bad in (-1.0, float("nan"), True):
        with pytest.raises(ValueError):
            RebalanceBot(write_portfolio(tmp_path), deposit=bad)


def test_main_passes_a_one_off_deposit_only_with_once(monkeypatch, tmp_path):
    import bot.rebalance_bot as rebalance_bot
    import main

    created = {}

    class FakeBot:
        def __init__(self, portfolio_path, **kwargs):
            created.update(kwargs)

        async def run_guarded(self):
            return tmp_path / "journal.json"

    monkeypatch.setattr(rebalance_bot, "RebalanceBot", FakeBot)
    path = write_portfolio(tmp_path)

    assert asyncio.run(main.main(["--portfolio", str(path), "--once", "--deposit", "250"])) == 0
    assert created["deposit"] == 250.0
    with pytest.raises(SystemExit):
        asyncio.run(main.main(["--portfolio", str(path), "--deposit", "250"]))
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["--deposit", "-5"])


def test_a_day_without_new_prices_does_not_assume_the_deposit_twice(tmp_path):
    # The journal is named after the date of the prices. On an exchange
    # holiday the run of the next day overwrites the journal that recorded
    # the deposit; the deposit ledger still knows it was assumed.
    path = deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 15})

    def run(day):
        bot = RebalanceBot(
            path,
            # The prices stay those of 9 December: every run writes the same journal.
            refresh=lambda portfolio, contribution=0.0: (
                tmp_path / "plan.json",
                plan_with([], {"A": 0.0}),
            ),
            clock=lambda: datetime(2026, 12, day, 22, 30, tzinfo=timezone.utc),
        )
        return json.loads(bot.run_once().read_text())["deposit"]["scheduled"]

    assert run(15) == 500.0
    assert run(16) == 0.0  # overwrites the journal of the 15th
    assert run(17) == 0.0  # before the fix: 500 again
    ledger = json.loads((tmp_path / "reports" / "deposit-ledger.json").read_text())
    assert ledger == {
        "entries": [{"date": "2026-12-15", "every": "monthly", "on": None, "amount": 500.0}]
    }


def test_a_rerun_on_the_same_day_keeps_one_ledger_entry(tmp_path):
    from datetime import date

    from bot.rebalance_bot import record_deposit

    reports = tmp_path / "reports"
    record_deposit(reports, date(2026, 12, 15), "monthly", None, 500.0)
    record_deposit(reports, date(2026, 12, 15), "monthly", None, 500.0)
    record_deposit(reports, date(2026, 12, 1), "once", "2026-12-01", 1000.0)

    ledger = json.loads((reports / "deposit-ledger.json").read_text())
    assert [entry["date"] for entry in ledger["entries"]] == ["2026-12-01", "2026-12-15"]


def test_an_unreadable_deposit_ledger_assumes_no_deposit(tmp_path):
    from datetime import date

    from backtesting.portfolio_file import load_portfolio_file
    from bot.rebalance_bot import record_deposit, scheduled_deposit

    portfolio = load_portfolio_file(
        deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 3})
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "deposit-ledger.json").write_text("{not json")

    # Better no deposit than one that may already have been planned.
    assert scheduled_deposit(portfolio, date(2026, 12, 4)) == 0.0

    # Recording keeps the broken file aside and starts a valid ledger.
    record_deposit(reports, date(2026, 12, 4), "monthly", None, 500.0)
    assert (reports / "deposit-ledger.json.broken").read_text() == "{not json"
    assert scheduled_deposit(portfolio, date(2026, 12, 5)) == 0.0


def test_a_buy_cut_below_min_order_by_the_limits_is_blocked():
    # B has 995 of a 1,000 position cap left: the limits cut the 300 buy to
    # 5, below the rule's min_order of 25; the cash stays.
    plan = replace(
        plan_with(
            [order("BUY", "A", 300.0), order("BUY", "B", 300.0)],
            values={"A": 0.0, "B": 995.0},
            cash=600.0,
        ),
        rule=RebalanceRule(min_order=25.0),
    )

    buy_a, buy_b = apply_risk_limits(plan, LIMITS)

    assert buy_a.status == "OK" and buy_a.notional == pytest.approx(300.0)
    assert buy_b.status == "BLOCKED" and buy_b.quantity == 0.0
    assert "max_position_value 1000" in buy_b.reason
    assert "below min_order 25 after limits" in buy_b.reason


def test_a_sale_cut_below_min_order_is_blocked_and_frees_no_cash():
    plan = replace(
        plan_with(
            [order("SELL", "A", 2000.0), order("BUY", "B", 450.0)],
            values={"A": 5000.0, "B": 0.0},
        ),
        rule=RebalanceRule(min_order=25.0),
    )
    tiny = RiskLimits(max_order_value=20.0, max_position_value=1000.0)

    sell, buy = apply_risk_limits(plan, tiny)

    assert sell.status == buy.status == "BLOCKED"
    assert "below min_order 25 after limits" in sell.reason
    assert sell.notional == buy.notional == 0.0


def test_an_uncut_order_is_not_blocked_by_min_order_rounding():
    plan = replace(
        plan_with([order("BUY", "A", 25.0, price=3.0)], values={"A": 0.0}, cash=100.0),
        rule=RebalanceRule(min_order=25.0),
    )

    (checked,) = apply_risk_limits(plan, RiskLimits(quantity_precision=0))

    # 8 shares of 3.00 = 24: below min_order by rounding only, not by a limit.
    assert checked.status == "OK" and checked.quantity == 8.0


def _cash_journal(tmp_path, generated_at, cash, name=None):
    reports = tmp_path / "reports"
    reports.mkdir(exist_ok=True)
    name = name or f"dry-run-{generated_at[:10]}.json"
    (reports / name).write_text(json.dumps({"generated_at": generated_at, "cash": cash}))


def _arrival_bot(tmp_path, cash, day=15, calls=None):
    from backtesting.rebalance import Holdings

    calls = calls if calls is not None else []
    loaded = []

    def loader():
        loaded.append(1)
        return Holdings(cash=cash)

    def refresh(portfolio, contribution=0.0, holdings_loader=None):
        calls.append((contribution, holdings_loader().cash))
        return tmp_path / "plan.json", plan_with([], {"A": 0.0}, cash=cash)

    bot = RebalanceBot(
        deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 15}),
        refresh=refresh,
        holdings_loader=loader,
        clock=lambda: datetime(2026, 12, day, 22, 30, tzinfo=timezone.utc),
    )
    return bot, calls, loaded


def test_a_deposit_that_already_arrived_as_cash_is_not_assumed_twice(tmp_path):
    _cash_journal(tmp_path, "2026-12-14T22:30:00+00:00", 100.0)
    # Yesterday 100 cash, today 600: the 500 deposit is already there.
    bot, calls, loaded = _arrival_bot(tmp_path, cash=600.0)

    journal = json.loads(bot.run_once().read_text())

    assert calls == [(0.0, 600.0)]
    assert loaded == [1]  # the holdings are read once and reused by the plan
    assert journal["deposit"]["scheduled"] == 0.0
    assert journal["deposit"]["arrived"] == 500.0
    assert journal["deposit"]["assumed"] is False
    assert journal["deposit"]["every"] == "monthly"
    ledger = json.loads((tmp_path / "reports" / "deposit-ledger.json").read_text())
    assert ledger["entries"] == [
        {"date": "2026-12-15", "every": "monthly", "on": None, "amount": 500.0, "arrived": True}
    ]

    # The next day the month's deposit counts as done.
    later, later_calls, _ = _arrival_bot(tmp_path, cash=600.0, day=16)
    later.run_once()
    assert later_calls == [(0.0, 600.0)]


def test_a_deposit_is_still_assumed_while_the_cash_has_not_risen(tmp_path):
    _cash_journal(tmp_path, "2026-12-14T22:30:00+00:00", 100.0)
    # A journal of today (a rerun) does not count as the earlier cash.
    _cash_journal(tmp_path, "2026-12-15T10:00:00+00:00", -1000.0, name="dry-run-x.json")
    bot, calls, _ = _arrival_bot(tmp_path, cash=450.0)

    journal = json.loads(bot.run_once().read_text())

    assert calls == [(500.0, 450.0)]
    assert journal["deposit"]["scheduled"] == 500.0
    assert journal["deposit"]["arrived"] == 0.0


def test_without_an_earlier_journal_the_deposit_is_assumed(tmp_path):
    bot, calls, _ = _arrival_bot(tmp_path, cash=5000.0)

    bot.run_once()

    assert calls == [(500.0, 5000.0)]


def test_unreadable_holdings_fall_back_to_assuming_the_deposit(tmp_path):
    path = deposit_portfolio(tmp_path, {"amount": 500, "every": "monthly", "day": 15})
    calls = []

    def refresh(portfolio, contribution=0.0):
        calls.append(contribution)
        return tmp_path / "plan.json", plan_with([], {"A": 0.0})

    # No holdings file exists: the check is skipped, the refresh decides.
    bot = RebalanceBot(
        path,
        refresh=refresh,
        clock=lambda: datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc),
    )
    bot.run_once()

    assert calls == [500.0]


def test_deposit_arrived_picks_the_latest_earlier_journal(tmp_path):
    from datetime import date

    from bot.rebalance_bot import deposit_arrived

    reports = tmp_path / "reports"
    _cash_journal(tmp_path, "2026-12-10T22:30:00+00:00", 0.0)
    _cash_journal(tmp_path, "2026-12-14T22:30:00+00:00", 400.0)
    (reports / "dry-run-broken.json").write_text("{not json")

    assert deposit_arrived(reports, date(2026, 12, 15), 900.0, 500.0) is True
    assert deposit_arrived(reports, date(2026, 12, 15), 899.0, 500.0) is False
    assert deposit_arrived(reports, date(2026, 12, 10), 900.0, 500.0) is False



# Cash the limits leave over, the cash after the checked orders and
# provisional prices.

def test_cash_the_position_cap_leaves_goes_to_an_underweight_asset_without_order():
    # As in the dry run of 17 December: the planned buys of C and D hit the
    # position cap; E is underweight too but had no planned order.
    plan = replace(
        portfolio_plan(
            12_000.0,
            [order("BUY", "C", 500.0), order("BUY", "D", 500.0)],
            {"A": 2_300.0, "B": 2_200.0, "C": 1_500.0, "D": 1_500.0, "E": 1_700.0, "F": 1_800.0},
        ),
        rule=RebalanceRule(min_order=25.0),
    )
    limits = RiskLimits(max_order_value=5_000.0, max_position_value=1_800.0)

    checked = apply_risk_limits(plan, limits)

    buy_c, buy_d, added = checked
    assert buy_c.notional == buy_d.notional == pytest.approx(300.0)
    # 400 left: E (300 short of its 2,000 target) has 100 room under the cap;
    # F, also short, has none; A and B are above target.
    assert (added.asset, added.status, added.planned_quantity) == ("E", "OK", 0.0)
    assert added.notional == pytest.approx(100.0)
    assert added.reason == "added: cash left after limits"
    assert cash_after_limits(plan, checked) == pytest.approx(300.0)


def test_added_buys_fill_the_largest_shortfall_first_up_to_target():
    plan = replace(
        portfolio_plan(
            6_000.0,
            [order("BUY", "A", 1_500.0)],
            {"A": 0.0, "B": 1_000.0, "C": 1_300.0, "D": 1_500.0},
            target=0.25,
        ),
        rule=RebalanceRule(min_order=25.0),
    )
    limits = RiskLimits(max_order_value=300.0, max_position_value=10_000.0)

    buy_a, add_b, add_c = apply_risk_limits(plan, limits)

    # 1,200 left: B is 500 short (cut to the 300 order cap), C 200 short;
    # D is on target and gets nothing.
    assert buy_a.notional == pytest.approx(300.0)
    assert (add_b.asset, add_b.notional) == ("B", pytest.approx(300.0))
    assert (add_c.asset, add_c.notional) == ("C", pytest.approx(200.0))


def test_added_buys_pay_the_same_slippage_and_fee_as_the_planned_ones():
    planned = PlannedOrder("BUY", "A", 1_000.0 / 10.1, 10.1, 1_000.0, 10.0, 0.0)
    plan = replace(
        portfolio_plan(4_000.0, [planned], {"A": 0.0, "B": 0.0}, target=0.5),
        rule=RebalanceRule(min_order=25.0),
    )
    limits = RiskLimits(max_order_value=5_000.0, max_position_value=400.0)

    buy_a, add_b = apply_risk_limits(plan, limits)

    assert add_b.price == pytest.approx(10.1)
    assert add_b.fee == pytest.approx(add_b.notional * 0.01)
    assert add_b.notional <= 400.0
    assert buy_a.notional + buy_a.fee + add_b.notional + add_b.fee <= 1_010.0 + 1e-9


def test_nothing_is_added_without_a_planned_buy_or_when_blocked():
    # A plan that keeps its cash (no buy) adds nothing.
    keeps_cash = portfolio_plan(6_000.0, [], {"A": 0.0, "B": 3_000.0}, target=0.5)
    assert apply_risk_limits(keeps_cash, LIMITS) == ()

    # Stale prices block every order; nothing is added either.
    stale = portfolio_plan(
        6_000.0, [order("BUY", "A", 3_000.0)], {"A": 0.0, "B": 1_000.0}, target=0.5,
        stale=True,
    )
    (blocked,) = apply_risk_limits(stale)
    assert blocked.status == "BLOCKED"


def test_leftover_below_min_order_adds_nothing():
    plan = replace(
        portfolio_plan(
            2_000.0, [order("BUY", "A", 520.0)], {"A": 480.0, "B": 500.0}, target=0.5,
        ),
        rule=RebalanceRule(min_order=25.0),
    )
    # The cap leaves 20 of the planned 520: below min_order 25.
    limits = RiskLimits(max_order_value=500.0, max_position_value=10_000.0)

    (buy_a,) = apply_risk_limits(plan, limits)

    assert buy_a.notional == pytest.approx(500.0)


@pytest.mark.parametrize(
    ("as_of", "now", "expected"),
    [
        # 13:58 in Frankfurt on the price date: unfinished bar.
        (datetime(2026, 12, 17), datetime(2026, 12, 17, 12, 58, tzinfo=timezone.utc), True),
        # 18:30 in Frankfurt: final.
        (datetime(2026, 12, 17), datetime(2026, 12, 17, 17, 30, tzinfo=timezone.utc), False),
        # Prices of yesterday are final whatever the time.
        (datetime(2026, 12, 16), datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc), False),
        # The regular 22:30 run.
        (datetime(2026, 12, 17), datetime(2026, 12, 17, 21, 30, tzinfo=timezone.utc), False),
    ],
)
def test_prices_of_today_are_provisional_before_the_close(as_of, now, expected):
    assert prices_provisional(as_of, now) is expected


def test_the_journal_flags_provisional_prices_and_the_checked_cash(tmp_path, caplog):
    plan = replace(
        plan_with([order("BUY", "A", 2_000.0)], values={"A": 0.0}, cash=2_000.0),
        cash_after=2.2737367544323206e-13,
    )
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: (tmp_path / "plan.json", plan),
        limits=LIMITS,
        # 13:00 in Frankfurt on the price date of the plan (9 December).
        clock=lambda: datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
    )

    with caplog.at_level("WARNING"):
        journal = json.loads(bot.run_once().read_text())

    assert journal["provisional_prices"] is True
    assert "vorläufig" in caplog.text
    assert journal["cash_after"] == 0.0
    assert journal["cash_after_checked"] == pytest.approx(1_500.0)
    assert journal["orders"][0]["fee"] == 0.0


# Early warning that the fixed 5,000 EUR position cap starts to shape the
# portfolio (variant A of the cap discussion: no limit changes).

from bot.rebalance_bot import position_cap_warning


def six_asset_plan(equity):
    weights = (0.1667, 0.1667, 0.1667, 0.1667, 0.1666, 0.1666)
    rows = tuple(
        AssetRow(f"X{i}", 0.0, 10.0, equity * weight, weight, weight, 0.0, 0.0)
        for i, weight in enumerate(weights)
    )
    return replace(portfolio_plan(equity, [], {}), rows=rows, rule=RebalanceRule(band=0.03))


@pytest.mark.parametrize(
    ("equity", "warned"),
    [
        (4_941.0, 0),  # the real depot of 14 December
        (25_000.0, 0),  # 0.1967 x 25,000 = 4,917.5: cap still above target + band
        # The four 16.67 % assets from 25,419 (0.1967 x 25,425 = 5,001),
        # the two 16.66 % ones from 25,432.
        (25_425.0, 4),
        (25_500.0, 6),
        (37_345.0, 6),  # the example holdings of the dry run
    ],
)
def test_the_cap_warning_starts_once_the_cap_is_below_target_plus_band(equity, warned):
    warning = position_cap_warning(six_asset_plan(equity), PORTFOLIO_RISK_LIMITS)

    if not warned:
        assert warning is None
        return
    assert len(warning["assets"]) == warned
    assert warning["position_cap"] == 5_000.0
    assert warning["below_target_from"] == pytest.approx(5_000.0 / 0.1667)
    assert "Ab 29.994 € Depotwert erreichen sie ihr Ziel nicht mehr" in warning["message"]
    assert "Freigabe nötig" in warning["message"]


def test_no_cap_warning_for_fixed_limits_or_an_unusable_depot_value():
    assert position_cap_warning(six_asset_plan(40_000.0), LIMITS) is None
    for equity in (0.0, float("nan"), -1.0):
        plan = replace(six_asset_plan(40_000.0), equity=equity)
        assert position_cap_warning(plan, PORTFOLIO_RISK_LIMITS) is None


def test_the_journal_and_log_carry_the_cap_warning(tmp_path, caplog):
    plan = six_asset_plan(37_345.0)
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: (tmp_path / "plan.json", plan),
        clock=lambda: datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc),
    )

    with caplog.at_level("WARNING"):
        journal = json.loads(bot.run_once().read_text())

    warning = journal["position_cap_warning"]
    assert warning["assets"] == [f"X{i}" for i in range(6)]
    assert "Fester Positions-Cap 5.000 €" in caplog.text
    # Only a warning: the limits that applied are unchanged.
    assert journal["risk_limits"]["max_position_value"] == 5_000.0

    small = tmp_path / "small"
    small.mkdir()
    bot = RebalanceBot(
        write_portfolio(small),
        refresh=lambda portfolio: (small / "plan.json", six_asset_plan(4_941.0)),
        clock=lambda: datetime(2026, 12, 14, 22, 30, tzinfo=timezone.utc),
    )
    assert json.loads(bot.run_once().read_text())["position_cap_warning"] is None
