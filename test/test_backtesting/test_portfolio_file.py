import json
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.cli import main, run_refresh
from backtesting.models import OHLCVBar
from backtesting.portfolio_file import load_portfolio_file
from backtesting.reporting import load_rebalance_report

NOW = datetime(2026, 12, 10, 22, 0, tzinfo=timezone.utc)
PRICES = {"AAA.DE": 100.0, "BBB.DE": 50.0}


class FakeProvider:
    calls = []

    def __init__(self):
        self.last_repairs = {"dropped": 0, "clamped": 0, "spikes": 0}

    def fetch(self, ticker, period, interval, start=None, end=None, repair=False):
        FakeProvider.calls.append((ticker, period, interval, repair))
        price = PRICES[ticker]
        return [
            OHLCVBar(datetime(2026, 12, 1) + timedelta(days=i), price, price, price, price, 1.0)
            for i in range(9)
        ]


def write_portfolio(tmp_path, **overrides):
    data = {
        "name": "test",
        "assets": {"aaa.de": {"weight": 0.5, "exemption": 0.3}, "BBB.DE": {"fund": False}},
        "rule": {"band": 0.03, "every_days": 365},
        "costs": {"fee_rate": 0.0, "slippage_rate": 0.0},
        "tax": {"allowance": 0.0},
        "history": "1y",
        "data_dir": str(tmp_path / "data"),
        "holdings_file": str(tmp_path / "holdings.json"),
        "report_dir": str(tmp_path / "reports"),
    }
    data.update(overrides)
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(data))
    (tmp_path / "holdings.json").write_text(json.dumps({
        "cash": 0,
        "lots": {
            "AAA.DE": [{"quantity": 70, "unit_cost": 80.0, "bought": "2024-01-02"}],
            "BBB.DE": [{"quantity": 60, "unit_cost": 50.0}],
        },
    }))
    return path


def test_portfolio_file_fills_missing_weights_and_builds_the_tax_config(tmp_path):
    portfolio = load_portfolio_file(write_portfolio(tmp_path))

    assert portfolio.tickers == ("AAA.DE", "BBB.DE")
    assert portfolio.weights == {"AAA.DE": 0.5, "BBB.DE": 0.5}
    assert portfolio.tax_config.exemptions == {"AAA.DE": 0.3}
    assert portfolio.tax_config.non_funds == frozenset({"BBB.DE"})
    assert portfolio.tax_config.allowance == 0.0
    assert portfolio.snapshot_path("AAA.DE").name == "aaa.de-1d.json"

    no_tax = load_portfolio_file(write_portfolio(tmp_path, tax=None))
    assert no_tax.tax_config is None


@pytest.mark.parametrize(
    "assets",
    [
        {},
        {"A": {"weight": 0.7}, "B": {"weight": 0.6}},
        {"A": {"weight": -0.1}},
        {"A": {"exemption": 1.2}},
        {"A": {"fund": False, "exemption": 0.3}},
        {"A": {"colour": "red"}},
        {"A": {}, "a": {}},
    ],
)
def test_invalid_portfolio_files_are_rejected(tmp_path, assets):
    with pytest.raises(ValueError):
        load_portfolio_file(write_portfolio(tmp_path, assets=assets))


def test_refresh_captures_repaired_snapshots_and_writes_the_plan(tmp_path):
    FakeProvider.calls = []
    portfolio = load_portfolio_file(write_portfolio(tmp_path))

    report_path, plan = run_refresh(portfolio, provider_factory=FakeProvider, now=lambda: NOW)

    assert FakeProvider.calls == [
        ("AAA.DE", "1y", "1d", True),
        ("BBB.DE", "1y", "1d", True),
    ]
    assert portfolio.snapshot_path("AAA.DE").exists()
    assert report_path == tmp_path / "reports" / "rebalance-2026-12-09.json"
    report = load_rebalance_report(report_path)
    assert report["orders_submitted"] is False
    # 70/30 against 50/50: sell 20 AAA, buy BBB with the proceeds after tax.
    assert [(o["side"], o["asset"]) for o in report["orders"]] == [
        ("SELL", "AAA.DE"), ("BUY", "BBB.DE"),
    ]
    assert plan.orders[0].estimated_tax > 0
    assert not plan.stale


def test_refresh_command_without_capture_uses_existing_snapshots(tmp_path, capsys):
    path = write_portfolio(tmp_path)
    run_refresh(load_portfolio_file(path), provider_factory=FakeProvider, now=lambda: NOW)

    assert main(["refresh", "--portfolio", str(path), "--no-capture"]) == 0
    printed = capsys.readouterr().out
    assert "Portfolio: test" in printed and "NOT submitted" in printed

    with pytest.raises(SystemExit):
        main(["refresh", "--portfolio", str(tmp_path / "missing.json")])


def test_invest_cash_buys_underweight_assets_before_the_rebalancing_is_due(tmp_path):
    path = write_portfolio(tmp_path, rule={"band": 0.03, "every_days": 365, "invest_cash": True})
    (tmp_path / "holdings.json").write_text(json.dumps({
        "cash": 2000,
        "last_rebalance": "2026-10-01",
        "lots": {
            "AAA.DE": [{"quantity": 50, "unit_cost": 80.0}],
            "BBB.DE": [{"quantity": 60, "unit_cost": 50.0}],
        },
    }))
    portfolio = load_portfolio_file(path)
    assert portfolio.invest_cash is True

    _, plan = run_refresh(portfolio, provider_factory=FakeProvider, now=lambda: NOW)

    # 5000 A, 3000 B, 2000 cash: the cash goes to B, nothing is sold.
    assert not plan.due
    assert [(o.side, o.asset) for o in plan.orders] == [("BUY", "BBB.DE")]
    assert plan.orders[0].notional == pytest.approx(2000.0)

    _, plan = run_refresh(
        portfolio, provider_factory=FakeProvider, now=lambda: NOW,
        invest_cash=False, contribution=0.0,
    )
    assert plan.orders == ()

    with pytest.raises(ValueError):
        load_portfolio_file(write_portfolio(tmp_path, rule={"invest_cash": "yes"}))


def test_hard_band_turns_on_the_tax_aware_mode_and_is_reported(tmp_path):
    assert load_portfolio_file(write_portfolio(tmp_path)).rule.hard_band is None
    path = write_portfolio(
        tmp_path, rule={"band": 0.03, "every_days": 365, "hard_band": 0.10}
    )
    portfolio = load_portfolio_file(path)
    assert portfolio.rule.hard_band == 0.10

    report_path, plan = run_refresh(portfolio, provider_factory=FakeProvider, now=lambda: NOW)

    # 7000 A (+20 pts) is outside the hard band: sold back to target.
    assert [(o.side, o.asset) for o in plan.orders] == [("SELL", "AAA.DE"), ("BUY", "BBB.DE")]
    report = load_rebalance_report(report_path)
    assert report["rule"]["hard_band"] == 0.10
    assert report["orders"][0]["realised_gain"] == pytest.approx(plan.orders[0].realised_gain)
    assert report["allowance_left"] == 0.0

    for bad in ({"band": 0.05, "hard_band": 0.03}, {"hard_band": "wide"}):
        with pytest.raises(ValueError):
            load_portfolio_file(write_portfolio(tmp_path, rule=bad))


def test_the_ucits_template_is_valid():
    portfolio = load_portfolio_file("examples/portfolio.ucits.json")
    assert portfolio.rule.hard_band is not None
    assert portfolio.rule.hard_band >= portfolio.rule.band
    assert portfolio.tax_config.allowance == 1000.0
    assert portfolio.rule.buys == "most_underweight"
    assert portfolio.rule.min_order == 25.0
    # The template assumes no deposit; the amount is personal.
    assert portfolio.deposit is None


def test_deposit_and_buy_options_are_read_from_the_portfolio_file(tmp_path):
    from datetime import date

    plain = load_portfolio_file(write_portfolio(tmp_path))
    assert plain.deposit is None
    assert (plain.rule.buys, plain.rule.min_order) == ("proportional", 1.0)

    portfolio = load_portfolio_file(write_portfolio(
        tmp_path,
        rule={"min_order": 25, "buys": "most_underweight"},
        deposit={"amount": 500, "every": "monthly", "day": 3},
    ))
    assert (portfolio.rule.buys, portfolio.rule.min_order) == ("most_underweight", 25.0)
    assert (portfolio.deposit.amount, portfolio.deposit.every, portfolio.deposit.day) == (
        500.0, "monthly", 3,
    )
    once = load_portfolio_file(write_portfolio(
        tmp_path, deposit={"amount": 1000, "every": "once", "on": "2026-12-15"}
    ))
    assert once.deposit.on == date(2026, 12, 15)


@pytest.mark.parametrize(
    "deposit",
    [
        {"amount": 0},
        {"amount": -50},
        {"every": "monthly"},
        {"amount": 500, "every": "weekly"},
        {"amount": 500, "day": 31},
        {"amount": 500, "every": "once"},
        {"amount": 500, "every": "monthly", "on": "2026-12-15"},
        {"amount": 500, "colour": "red"},
        500,
    ],
)
def test_invalid_deposits_are_rejected(tmp_path, deposit):
    with pytest.raises(ValueError):
        load_portfolio_file(write_portfolio(tmp_path, deposit=deposit))
