from datetime import datetime, timedelta, timezone

import pytest

from backtesting.indicators import calculate_indicator_series
from backtesting.models import OHLCVBar, StrategyConfig


def make_bars(closes: list[float]) -> list[OHLCVBar]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=close,
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1000.0,
        )
        for index, close in enumerate(closes)
    ]


def test_indicators_require_sufficient_history():
    bars = make_bars([100.0 + index for index in range(10)])

    result = calculate_indicator_series(bars, StrategyConfig())

    assert result["sma_fast"].isna().all()
    assert result["sma_slow"].isna().all()
    assert result["rsi"].isna().all()


def test_indicators_calculate_sma_and_rsi():
    bars = make_bars([100.0 + index for index in range(60)])

    result = calculate_indicator_series(bars, StrategyConfig())

    assert result["sma_fast"].iloc[-1] == pytest.approx(
        sum(range(140, 160)) / 20
    )
    assert result["sma_slow"].iloc[-1] == pytest.approx(
        sum(range(110, 160)) / 50
    )
    assert result["rsi"].iloc[-1] == pytest.approx(100.0)


def test_rsi_is_bounded():
    closes = [
        100.0 + ((index % 8) - 4) * 2
        for index in range(100)
    ]

    result = calculate_indicator_series(
        make_bars(closes),
        StrategyConfig(),
    )

    valid_rsi = result["rsi"].dropna()

    assert not valid_rsi.empty
    assert valid_rsi.between(0.0, 100.0).all()


def test_future_prices_do_not_change_past_indicators():
    closes = [100.0 + index * 0.2 for index in range(80)]
    original = calculate_indicator_series(
        make_bars(closes),
        StrategyConfig(),
    )

    extended = calculate_indicator_series(
        make_bars(closes + [500.0, 10.0, 900.0]),
        StrategyConfig(),
    )

    assert original.iloc[-1].equals(extended.iloc[79])


def test_duplicate_timestamps_are_rejected():
    bars = make_bars([100.0, 101.0, 102.0])
    bars[2] = OHLCVBar(
        timestamp=bars[1].timestamp,
        open=102.0,
        high=103.0,
        low=101.0,
        close=102.0,
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        calculate_indicator_series(bars, StrategyConfig())
