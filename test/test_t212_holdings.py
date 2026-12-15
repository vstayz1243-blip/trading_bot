import json
import logging
from datetime import date
from types import SimpleNamespace

import pytest

from backtesting.portfolio_file import load_portfolio_file
from backtesting.rebalance import Holdings
from bot.t212_holdings import (
    ReadOnlyTrading212,
    holdings_from_trading212,
    trading212_holdings_loader,
)


class FakeClient:
    """Records every call; order methods fail the test if touched."""

    def __init__(self, positions=None, summary=None, instruments=None):
        self.calls = []
        self.closed = False
        self.positions = positions if positions is not None else [
            {"instrument": {"ticker": "IUSAd_EQ", "currencyCode": "EUR"},
             "quantity": 10, "averagePricePaid": 50.0},
            {"instrument": {"ticker": "AAPL_US_EQ", "currencyCode": "USD"},
             "quantity": 1, "averagePricePaid": 150.0},
        ]
        self.summary = summary or {"currency": "EUR", "cash": {"availableToTrade": 1234.5}}
        self.instruments = instruments if instruments is not None else []

    def get_positions(self):
        self.calls.append("get_positions")
        return self.positions

    def get_account_summary(self):
        self.calls.append("get_account_summary")
        return self.summary

    def get_instruments(self):
        self.calls.append("get_instruments")
        return self.instruments

    def place_market_order(self, *args, **kwargs):  # pragma: no cover
        raise AssertionError("no order may be placed")

    def close(self):
        self.closed = True


MAP = {"IUSAd_EQ": "IUSA.DE"}


def test_positions_become_one_lot_at_the_average_price():
    client = FakeClient()
    base = Holdings(cash=0.0, last_rebalance=date(2026, 1, 5), allowance_used=200.0)

    holdings, unmapped = holdings_from_trading212(ReadOnlyTrading212(client), MAP, base)

    assert holdings.cash == 1234.5
    (lot,) = holdings.lots["IUSA.DE"]
    assert (lot.quantity, lot.unit_cost, lot.bought) == (10.0, 50.0, None)
    assert (holdings.last_rebalance, holdings.allowance_used) == (date(2026, 1, 5), 200.0)
    assert unmapped == ("AAPL_US_EQ",)
    assert set(client.calls) == {"get_positions", "get_account_summary"}


def test_the_wrapper_exposes_no_order_methods():
    wrapper = ReadOnlyTrading212(FakeClient())
    public = {name for name in dir(wrapper) if not name.startswith("_")}
    assert public == {"get_positions", "get_account_summary", "get_instruments"}
    with pytest.raises(TypeError):
        holdings_from_trading212(FakeClient(), MAP)


@pytest.mark.parametrize(
    "positions, summary",
    [
        ([{"instrument": {"ticker": "IUSAd_EQ", "currencyCode": "USD"},
           "quantity": 1, "averagePricePaid": 1.0}], None),
        ([{"instrument": {"ticker": "IUSAd_EQ"}, "quantity": 1, "averagePricePaid": 0}], None),
        ([], {"currency": "USD", "cash": {"availableToTrade": 1.0}}),
        ([], {"currency": "EUR"}),
        ([{"instrument": {}, "quantity": 1}], None),
        ([], {"currency": "EUR", "cash": {"availableToTrade": -150.0}}),
        ([{"instrument": {"ticker": "IUSAd_EQ"}, "quantity": 1, "averagePricePaid": 50.0}], None),
    ],
)
def test_unexpected_account_data_is_rejected(positions, summary):
    with pytest.raises(ValueError):
        holdings_from_trading212(ReadOnlyTrading212(FakeClient(positions, summary)), MAP)


def write_portfolio(tmp_path, **extra):
    data = {
        "assets": {"IUSA.DE": {"weight": 1.0, "trading212": "IUSAd_EQ"}},
        "holdings_source": "trading212",
        "holdings_file": str(tmp_path / "holdings.json"),
    }
    data.update(extra)
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(data))
    return path


def test_loader_uses_the_holdings_file_for_tax_state_and_closes_the_client(tmp_path):
    (tmp_path / "holdings.json").write_text(json.dumps({"cash": 0, "loss_pot": 50.0}))
    portfolio = load_portfolio_file(write_portfolio(tmp_path))
    clients = []

    def factory(path):
        clients.append(path)
        client = FakeClient()
        factory.client = client
        return client

    holdings = trading212_holdings_loader(portfolio, "creds.json", client_factory=factory)()

    assert clients == ["creds.json"]
    assert factory.client.closed
    assert holdings.loss_pot == 50.0 and holdings.quantity("IUSA.DE") == 10.0


def test_loader_logs_positions_outside_the_portfolio_at_info_level(tmp_path, caplog):
    portfolio = load_portfolio_file(write_portfolio(tmp_path))

    with caplog.at_level(logging.DEBUG, logger="bot.t212_holdings"):
        holdings = trading212_holdings_loader(
            portfolio, "creds.json", client_factory=lambda path: FakeClient()
        )()

    records = [r for r in caplog.records if r.name == "bot.t212_holdings"]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "Positionen außerhalb des Portfolios (nicht berücksichtigt): AAPL_US_EQ")
    ]
    assert holdings.quantity("IUSA.DE") == 10.0
    assert "AAPL_US_EQ" not in holdings.lots


def test_loader_logs_nothing_when_every_position_is_mapped(tmp_path, caplog):
    portfolio = load_portfolio_file(write_portfolio(tmp_path))
    client = FakeClient(positions=[
        {"instrument": {"ticker": "IUSAd_EQ", "currencyCode": "EUR"},
         "quantity": 10, "averagePricePaid": 50.0},
    ])

    with caplog.at_level(logging.DEBUG, logger="bot.t212_holdings"):
        trading212_holdings_loader(portfolio, "creds.json", client_factory=lambda path: client)()

    assert not [r for r in caplog.records if r.name == "bot.t212_holdings"]


def test_portfolio_file_requires_a_trading212_ticker_for_every_asset(tmp_path):
    with pytest.raises(ValueError):
        load_portfolio_file(write_portfolio(
            tmp_path, assets={"IUSA.DE": {"trading212": "IUSAd_EQ"}, "EXSA.DE": {}}
        ))
    with pytest.raises(ValueError):
        load_portfolio_file(write_portfolio(tmp_path, holdings_source="broker"))
    portfolio = load_portfolio_file(write_portfolio(tmp_path))
    assert portfolio.trading212_tickers == {"IUSAd_EQ": "IUSA.DE"}


def test_bot_passes_the_loader_to_refresh(tmp_path):
    from datetime import datetime

    from backtesting.rebalance import RebalancePlan, RebalanceRule
    from bot.rebalance_bot import RebalanceBot

    plan = RebalancePlan(
        as_of=datetime(2026, 12, 9), equity=1.0, cash=0.0, due=False, reason="Not due",
        rule=RebalanceRule(), rows=(), orders=(), estimated_tax=0.0, cash_after=0.0,
        stale=False,
    )

    seen = {}

    def fake_refresh(portfolio, holdings_loader=None):
        seen["loader"] = holdings_loader
        return tmp_path / "plan.json", plan

    loader = lambda: Holdings(cash=0.0)  # noqa: E731
    bot = RebalanceBot(
        write_portfolio(tmp_path, report_dir=str(tmp_path / "r")),
        refresh=fake_refresh,
        holdings_loader=loader,
        clock=lambda: datetime(2026, 12, 9, 22, 30),
    )
    bot.run_once()
    assert seen["loader"] is loader


def test_main_rereads_the_portfolio_file_for_every_holdings_load(tmp_path, monkeypatch):
    import asyncio

    import bot.rebalance_bot as rebalance_bot
    import bot.t212_holdings as t212
    import main

    path = write_portfolio(tmp_path)
    maps = []

    def fake_loader(portfolio, credentials_path):
        maps.append(portfolio.trading212_tickers)
        return lambda: Holdings(cash=0.0)

    captured = {}

    class FakeBot:
        def __init__(self, portfolio_path, run_at, holdings_loader, **kwargs):
            captured["loader"] = holdings_loader

        async def run_guarded(self):
            captured["loader"]()
            return tmp_path / "journal.json"

    monkeypatch.setattr(t212, "trading212_holdings_loader", fake_loader)
    monkeypatch.setattr(rebalance_bot, "RebalanceBot", FakeBot)

    asyncio.run(main.main(["--portfolio", str(path), "--once"]))
    data = json.loads(path.read_text())
    data["assets"]["IUSA.DE"]["trading212"] = "IUSAx_EQ"
    path.write_text(json.dumps(data))
    captured["loader"]()

    assert maps == [{"IUSAd_EQ": "IUSA.DE"}, {"IUSAx_EQ": "IUSA.DE"}]


def test_a_missing_position_currency_is_taken_from_the_instrument_list():
    # The demo positions endpoint leaves currencyCode empty.
    positions = [
        {"instrument": {"ticker": "IUSAd_EQ", "currencyCode": None},
         "quantity": 10, "averagePricePaid": 50.0},
        {"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 1, "averagePricePaid": 150.0},
    ]
    instruments = [
        {"ticker": "IUSAd_EQ", "currencyCode": "EUR"},
        {"ticker": "IEEMl_EQ", "currencyCode": "GBX"},
    ]
    client = FakeClient(positions, instruments=instruments)

    holdings, unmapped = holdings_from_trading212(ReadOnlyTrading212(client), MAP)

    assert holdings.lots["IUSA.DE"][0].quantity == 10.0
    assert unmapped == ("AAPL_US_EQ",)
    assert client.calls.count("get_instruments") == 1

    # A listed currency other than the plan's is still refused.
    london = [{"instrument": {"ticker": "IEEMl_EQ"}, "quantity": 2, "averagePricePaid": 30.0}]
    with pytest.raises(ValueError, match="GBX"):
        holdings_from_trading212(
            ReadOnlyTrading212(FakeClient(london, instruments=instruments)),
            {"IEEMl_EQ": "IQQE.DE"},
        )
    # Neither the position nor the list states it: error.
    with pytest.raises(ValueError, match="no currency"):
        holdings_from_trading212(
            ReadOnlyTrading212(FakeClient(london, instruments=[])),
            {"IEEMl_EQ": "IQQE.DE"},
        )


def test_the_instrument_list_is_only_fetched_when_needed():
    client = FakeClient()

    holdings_from_trading212(ReadOnlyTrading212(client), MAP)

    assert "get_instruments" not in client.calls
