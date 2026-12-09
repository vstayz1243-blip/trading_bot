from datetime import datetime

import pandas as pd
import pytest

from backtesting.data_provider import YahooFinanceDataProvider
from backtesting.models import OHLCVBar


@pytest.fixture
def provider():
    return YahooFinanceDataProvider()


@pytest.fixture
def market_data():
    return pd.DataFrame(
        {
            "Open": [100.0, 105.0, 110.0],
            "High": [108.0, 112.0, 115.0],
            "Low": [99.0, 103.0, 108.0],
            "Close": [106.0, 110.0, 113.0],
            "Volume": [1000, 1200, 1500],
        },
        index=pd.to_datetime(
            ["2026-01-01", "2026-01-02", "2026-01-03"]
        ),
    )


class TestYahooFinanceDataProvider:
    def test_fetch_converts_dataframe_to_ohlcv_bars(
        self, provider, market_data, monkeypatch
    ):
        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: market_data,
        )

        bars = provider.fetch("AAPL")

        assert len(bars) == 3
        assert isinstance(bars[0], OHLCVBar)
        assert bars[0].open == 100.0
        assert bars[0].high == 108.0
        assert bars[0].low == 99.0
        assert bars[0].close == 106.0
        assert bars[0].volume == 1000.0

    def test_download_uses_adjusted_daily_data(
        self, provider, market_data, monkeypatch
    ):
        captured = {}

        def fake_download(**kwargs):
            captured.update(kwargs)
            return market_data

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            fake_download,
        )

        provider.fetch("aapl")

        assert captured["tickers"] == "AAPL"
        assert captured["interval"] == "1d"
        assert captured["auto_adjust"] is True
        assert captured["progress"] is False
        assert captured["threads"] is False
        assert captured["multi_level_index"] is False
        assert captured["period"] == "1y"

    def test_fetch_supports_start_and_end_dates(
        self, provider, market_data, monkeypatch
    ):
        captured = {}

        def fake_download(**kwargs):
            captured.update(kwargs)
            return market_data

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            fake_download,
        )

        provider.fetch("AAPL", start="2026-01-01", end="2026-02-01")

        assert captured["start"] == "2026-01-01"
        assert captured["end"] == "2026-02-01"
        assert "period" not in captured

    def test_fetch_sorts_timestamps(
        self, provider, market_data, monkeypatch
    ):
        unsorted = market_data.iloc[::-1]

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: unsorted,
        )

        bars = provider.fetch("AAPL")

        assert bars[0].timestamp < bars[1].timestamp
        assert bars[1].timestamp < bars[2].timestamp

    def test_fetch_handles_multiindex_columns(
        self, provider, market_data, monkeypatch
    ):
        multiindex_data = market_data.copy()
        multiindex_data.columns = pd.MultiIndex.from_product(
            [multiindex_data.columns, ["AAPL"]]
        )

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: multiindex_data,
        )

        bars = provider.fetch("AAPL")

        assert len(bars) == 3
        assert bars[0].close == 106.0

    def test_fetch_rejects_empty_data(self, provider, monkeypatch):
        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: pd.DataFrame(),
        )

        with pytest.raises(ValueError, match="No historical data"):
            provider.fetch("AAPL")

    def test_fetch_rejects_missing_columns(
        self, provider, monkeypatch
    ):
        incomplete = pd.DataFrame(
            {"Open": [100.0], "Close": [105.0]}
        )

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: incomplete,
        )

        with pytest.raises(ValueError, match="Missing required"):
            provider.fetch("AAPL")

    def test_fetch_rejects_duplicate_timestamps(
        self, provider, market_data, monkeypatch
    ):
        duplicated = pd.concat([market_data, market_data.iloc[[0]]])

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: duplicated,
        )

        with pytest.raises(ValueError, match="duplicate timestamps"):
            provider.fetch("AAPL")

    def test_fetch_rejects_missing_values(
        self, provider, market_data, monkeypatch
    ):
        incomplete = market_data.copy()
        incomplete.loc[incomplete.index[0], "Close"] = float("nan")

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: incomplete,
        )

        with pytest.raises(ValueError, match="missing OHLCV"):
            provider.fetch("AAPL")

    def test_fetch_rejects_non_finite_values(
        self, provider, market_data, monkeypatch
    ):
        invalid = market_data.copy()
        invalid.loc[invalid.index[0], "Close"] = float("inf")

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: invalid,
        )

        with pytest.raises(ValueError, match="non-finite"):
            provider.fetch("AAPL")

    def test_fetch_rejects_invalid_ticker(self, provider):
        with pytest.raises(ValueError, match="Ticker"):
            provider.fetch(" ")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"start": "2026-01-01"},
            {"end": "2026-02-01"},
            {"start": "2026-02-01", "end": "2026-01-01"},
        ],
    )
    def test_fetch_rejects_invalid_date_arguments(self, provider, kwargs):
        with pytest.raises(ValueError):
            provider.fetch("AAPL", **kwargs)

    def test_fetch_rejects_invalid_ohlcv_values(
        self, provider, market_data, monkeypatch
    ):
        invalid = market_data.copy()
        invalid.loc[invalid.index[0], "Volume"] = -100.0

        monkeypatch.setattr(
            "backtesting.data_provider.yf.download",
            lambda **kwargs: invalid,
        )

        with pytest.raises(ValueError, match="Volume"):
            provider.fetch("AAPL")


def test_fetch_repairs_float_noise_from_price_adjustment(provider, monkeypatch):
    close = 104.09365844726562
    data = pd.DataFrame(
        {
            "Open": [103.8, 102.0],
            "High": [close - 1e-14, 104.0],
            "Low": [102.9, 102.0 + 1e-14],
            "Close": [close, 103.0],
            "Volume": [1000, 1000],
        },
        index=pd.to_datetime(["2007-04-20", "2007-04-23"]),
    )
    monkeypatch.setattr("backtesting.data_provider.yf.download", lambda **kwargs: data)

    first, second = provider.fetch("SPY")

    assert first.high == close
    assert second.low == 102.0


def test_fetch_still_rejects_real_ohlc_inconsistencies(provider, monkeypatch):
    data = pd.DataFrame(
        {"Open": [100.0], "High": [99.0], "Low": [98.0], "Close": [100.5], "Volume": [1]},
        index=pd.to_datetime(["2026-01-01"]),
    )
    monkeypatch.setattr("backtesting.data_provider.yf.download", lambda **kwargs: data)

    with pytest.raises(ValueError, match="High"):
        provider.fetch("SPY")


def broken_exchange_data():
    return pd.DataFrame(
        {
            "Open": [100.0, 0.0, 101.0, 102.0, 103.0],
            "High": [101.0, 101.0, 101.2, 102.5, 103.0],
            "Low": [99.0, 99.0, 100.0, 101.0, 102.0],
            # Bar 2: High 0.3 % below Close -> clamped; bar 3: Close 5 % above
            # High -> dropped.
            "Close": [100.5, 100.0, 101.5, 107.6, 102.5],
            "Volume": [1, 0, 1, 1, 1],
        },
        index=pd.to_datetime(
            ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]
        ),
    )


def test_fetch_without_repair_rejects_broken_exchange_data(provider, monkeypatch):
    monkeypatch.setattr(
        "backtesting.data_provider.yf.download", lambda **kwargs: broken_exchange_data()
    )

    with pytest.raises(ValueError):
        provider.fetch("IBCL.DE")


def test_fetch_with_repair_drops_and_clamps_and_counts(provider, monkeypatch):
    monkeypatch.setattr(
        "backtesting.data_provider.yf.download", lambda **kwargs: broken_exchange_data()
    )

    bars = provider.fetch("IBCL.DE", repair=True)

    assert [bar.timestamp.day for bar in bars] == [1, 5, 7]
    assert bars[1].high == 101.5
    assert provider.last_repairs == {"dropped": 2, "clamped": 1, "spikes": 0}
    assert provider.fetch("IBCL.DE", repair=True) and provider.last_repairs["dropped"] == 2


def test_repair_drops_isolated_spikes_but_keeps_real_moves(provider, monkeypatch):
    closes = [1.40, 1.41, 1.55, 1.41, 1.42, 1.30, 1.29, 1.30]
    # Bar 2 is a one-bar spike that reverts; bar 5 is a lasting move.
    frame = pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [0] * len(closes),
        },
        index=pd.date_range("2008-01-01", periods=len(closes), freq="B"),
    )
    monkeypatch.setattr("backtesting.data_provider.yf.download", lambda **kwargs: frame)

    assert len(provider.fetch("EURUSD=X")) == len(closes)
    bars = provider.fetch("EURUSD=X", repair=True)

    assert [bar.close for bar in bars] == [1.40, 1.41, 1.41, 1.42, 1.30, 1.29, 1.30]
    assert provider.last_repairs["spikes"] == 1
