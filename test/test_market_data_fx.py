"""Exchange rates of the market data service for prices quoted in pence.

Yahoo is faked; no request leaves the process.
"""

import pandas as pd
import pytest

import services.market_data as market_data
from execution.order_guards import OrderGuard
from services.market_data import MarketDataService, normalize_currency


class FakeTicker:
    """yfinance.Ticker stand-in: each FX pair closes at a fixed quote."""

    requested = []
    quotes = {"EURGBP=X": 0.85, "EURUSD=X": 1.10}

    def __init__(self, symbol):
        self.symbol = symbol
        FakeTicker.requested.append(symbol)

    def history(self, period, interval):
        quote = self.quotes.get(self.symbol)
        if quote is None:
            return pd.DataFrame()
        return pd.DataFrame({"Close": [quote]})


@pytest.fixture
def service(monkeypatch):
    FakeTicker.requested = []
    monkeypatch.setattr(market_data.yf, "Ticker", FakeTicker)
    return MarketDataService.__new__(MarketDataService)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("GBp", "GBX"),
        ("GBX", "GBX"),
        ("gbx", "GBX"),
        ("GBP", "GBP"),
        ("gbp", "GBP"),
        (" eur ", "EUR"),
        ("UNKNOWN", "UNKNOWN"),
    ],
)
def test_pence_are_told_apart_from_pounds(code, expected):
    assert normalize_currency(code) == expected


def test_a_pence_rate_is_the_pound_rate_divided_by_100(service):
    per_pound = service._get_fx_rate_to_account("GBP", "EUR")
    per_penny = service._get_fx_rate_to_account("GBX", "EUR")

    assert per_pound == pytest.approx(1 / 0.85)
    assert per_penny == pytest.approx(per_pound / 100)
    # Yahoo's spelling of pence gives the same rate.
    assert service._get_fx_rate_to_account("GBp", "EUR") == pytest.approx(per_penny)
    # Only the real pair is asked for, never a "EURGBX=X".
    assert set(FakeTicker.requested) == {"EURGBP=X"}


def test_pence_in_a_pound_account_need_no_fx_pair(service):
    assert service._get_fx_rate_to_account("GBX", "GBP") == pytest.approx(0.01)
    assert FakeTicker.requested == []


def test_a_missing_pound_rate_leaves_the_pence_rate_unknown(service, monkeypatch):
    monkeypatch.setattr(FakeTicker, "quotes", {})

    assert service._get_fx_rate_to_account("GBX", "EUR") is None


def test_other_currencies_are_unchanged(service):
    assert service._get_fx_rate_to_account("USD", "EUR") == pytest.approx(1 / 1.10)
    assert service._get_fx_rate_to_account("EUR", "EUR") == 1.0


def test_instrument_currencies_keep_pence(monkeypatch):
    class Client:
        def get_instruments(self):
            return [
                {"ticker": "VODl_EQ", "currencyCode": "GBX"},
                {"ticker": "BARCl_EQ", "currencyCode": "GBp"},
                {"ticker": "AAPL_US_EQ", "currencyCode": "usd"},
            ]

    service = MarketDataService.__new__(MarketDataService)
    service.trading212 = Client()
    service._instrument_currencies = None

    assert service._get_instrument_currencies() == {
        "VODl_EQ": "GBX",
        "BARCl_EQ": "GBX",
        "AAPL_US_EQ": "USD",
    }


def test_the_daily_limit_counts_a_pence_order_at_its_euro_value(service):
    # 1,000 shares at 500 pence are 5,000 GBP, about 5,882 EUR, not 500,000.
    rate = service._get_fx_rate_to_account("GBX", "EUR")

    notional = OrderGuard.notional_in_account_currency(1_000 * 500.0, "GBX", rate)

    assert notional == pytest.approx(5_000 / 0.85)
