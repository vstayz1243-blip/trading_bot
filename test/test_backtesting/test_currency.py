from datetime import datetime, timedelta, timezone

import pytest

from backtesting.cli import main
from backtesting.currency import convert_bars, convert_snapshot
from backtesting.models import OHLCVBar
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    load_json_snapshot,
    save_json_snapshot,
    snapshot_checksum,
)

START = datetime(2008, 1, 7, 21, 0)


def bar(day, close, high=None, low=None):
    return OHLCVBar(
        START + timedelta(days=day),
        close,
        high or close * 1.01,
        low or close * 0.99,
        close,
        100.0,
    )


def snapshot(ticker, bars):
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval="1d",
            source="yahoo_finance",
            captured_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )


def fx(day, rate):
    # FX bars carry midnight timestamps, as Yahoo's EURUSD=X does.
    stamp = datetime(2008, 1, 7) + timedelta(days=day)
    return OHLCVBar(stamp, rate, rate, rate, rate, 0.0)


def test_each_bar_uses_the_same_date_or_latest_earlier_rate():
    prices = [bar(day, 100.0 + day) for day in range(5)]
    # No FX bar on day 2 (holiday): it takes day 1's rate, never day 3's.
    rates = [fx(0, 1.25), fx(1, 1.6), fx(3, 2.0), fx(4, 1.0)]

    converted = convert_bars(prices, rates)

    assert [b.close for b in converted] == pytest.approx(
        [100 / 1.25, 101 / 1.6, 102 / 1.6, 103 / 2.0, 104 / 1.0]
    )
    assert [b.timestamp for b in converted] == [b.timestamp for b in prices]
    assert all(b.volume == 100.0 for b in converted)


def test_candles_stay_consistent_and_multiply_inverts_divide():
    prices = [bar(0, 50.0, high=52.0, low=49.0), bar(1, 51.0)]
    rates = [fx(0, 1.5), fx(1, 1.5)]

    there = convert_bars(prices, rates, "divide")
    back = convert_bars(there, rates, "multiply")

    assert there[0].high == pytest.approx(52.0 / 1.5)
    assert there[0].low == pytest.approx(49.0 / 1.5)
    assert [b.close for b in back] == pytest.approx([b.close for b in prices])


def test_a_constant_rate_only_rescales_returns_stay_equal():
    prices = [bar(day, 100.0 * 1.01**day) for day in range(10)]
    converted = convert_bars(prices, [fx(0, 1.3)])

    def returns(series):
        return [b.close / a.close - 1 for a, b in zip(series, series[1:])]

    assert returns(converted) == pytest.approx(returns(prices))


def test_bars_before_the_first_rate_are_dropped_and_recorded():
    prices = snapshot("SPY", [bar(day, 100.0) for day in range(4)])
    rates = snapshot("EURUSD=X", [fx(2, 1.25), fx(3, 1.25)])

    converted = convert_snapshot(prices, rates, "eur")

    assert converted.metadata.ticker == "SPY-EUR"
    assert len(converted.bars) == 2
    assert snapshot_checksum(rates) in converted.metadata.source
    assert "2 bars before the first FX bar dropped" in converted.metadata.source
    with pytest.raises(ValueError):
        convert_bars(prices.bars, [fx(10, 1.0)])
    with pytest.raises(ValueError):
        convert_bars(prices.bars, rates.bars, "add")
    with pytest.raises(ValueError):
        convert_snapshot(prices, rates, "€")


def test_convert_currency_command_writes_a_verified_snapshot(tmp_path, capsys):
    prices = save_json_snapshot(snapshot("SPY", [bar(d, 100.0) for d in range(3)]), tmp_path / "spy.json")
    rates = save_json_snapshot(snapshot("EURUSD=X", [fx(0, 1.25)]), tmp_path / "fx.json")
    out = tmp_path / "spy-eur.json"

    assert main(["convert-currency", "--snapshot", str(prices), "--fx-snapshot", str(rates), "--currency", "EUR", "--out", str(out)]) == 0

    converted = load_json_snapshot(out)
    assert converted.metadata.ticker == "SPY-EUR"
    assert [b.close for b in converted.bars] == pytest.approx([80.0] * 3)
    with pytest.raises(SystemExit):
        main(["convert-currency", "--snapshot", str(prices), "--fx-snapshot", str(rates), "--currency", "EUR", "--out", str(out)])
