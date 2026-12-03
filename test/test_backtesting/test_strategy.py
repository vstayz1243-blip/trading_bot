import pandas as pd

from backtesting.models import Signal, StrategyConfig
from backtesting.strategy import SMARsiStrategy


def make_indicators(
    fast: list[float],
    slow: list[float],
    rsi: list[float],
) -> pd.DataFrame:
    return pd.DataFrame({
        "sma_fast": fast,
        "sma_slow": slow,
        "rsi": rsi,
    })


def test_buy_signal_requires_bullish_trend_and_rsi_cross():
    indicators = make_indicators(
        fast=[101, 102, 103],
        slow=[100, 100, 100],
        rsi=[25, 29, 32],
    )

    signals = SMARsiStrategy().generate_signals(indicators)

    assert signals.tolist() == ["HOLD", "HOLD", "BUY"]


def test_sell_signal_when_rsi_crosses_exit_level():
    indicators = make_indicators(
        fast=[101, 102, 103],
        slow=[100, 100, 100],
        rsi=[65, 69, 72],
    )

    signals = SMARsiStrategy().generate_signals(indicators)

    assert signals.tolist() == ["HOLD", "HOLD", "SELL"]


def test_sell_signal_when_trend_turns_bearish():
    indicators = make_indicators(
        fast=[101, 102, 99],
        slow=[100, 100, 100],
        rsi=[35, 40, 45],
    )

    signals = SMARsiStrategy().generate_signals(indicators)

    assert signals.tolist() == ["HOLD", "HOLD", "SELL"]


def test_no_buy_signal_without_bullish_trend():
    indicators = make_indicators(
        fast=[99, 99, 99],
        slow=[100, 100, 100],
        rsi=[25, 29, 32],
    )

    signals = SMARsiStrategy().generate_signals(indicators)

    assert Signal.BUY.value not in signals.tolist()


def test_no_buy_signal_when_rsi_does_not_cross():
    indicators = make_indicators(
        fast=[101, 102, 103],
        slow=[100, 100, 100],
        rsi=[32, 35, 38],
    )

    signals = SMARsiStrategy().generate_signals(indicators)

    assert Signal.BUY.value not in signals.tolist()


def test_missing_indicator_column_is_rejected():
    indicators = pd.DataFrame({
        "sma_fast": [101],
        "sma_slow": [100],
    })

    try:
        SMARsiStrategy().generate_signals(indicators)
    except ValueError as exc:
        assert "Missing indicator columns" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
