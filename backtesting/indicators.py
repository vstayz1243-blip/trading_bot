from __future__ import annotations

import pandas as pd

from backtesting.models import OHLCVBar, StrategyConfig, TrendStrategyConfig


def calculate_indicator_series(
    bars: list[OHLCVBar],
    config: StrategyConfig,
) -> pd.DataFrame:
    """
    Calculate causal indicator series for historical OHLCV bars.

    Each row only uses information available up to and including
    that candle. No future data is used.
    """
    if not bars:
        raise ValueError("At least one OHLCV bar is required.")

    timestamps = [bar.timestamp for bar in bars]

    if any(
        current <= previous
        for previous, current in zip(timestamps, timestamps[1:])
    ):
        raise ValueError("OHLCV timestamps must be strictly increasing.")

    close = pd.Series(
        [bar.close for bar in bars],
        index=pd.DatetimeIndex(timestamps),
        dtype="float64",
        name="close",
    )

    sma_fast = close.rolling(
        window=config.sma_fast_period,
        min_periods=config.sma_fast_period,
    ).mean()

    sma_slow = close.rolling(
        window=config.sma_slow_period,
        min_periods=config.sma_slow_period,
    ).mean()

    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    average_gain = gains.ewm(
        alpha=1 / config.rsi_period,
        min_periods=config.rsi_period,
        adjust=False,
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / config.rsi_period,
        min_periods=config.rsi_period,
        adjust=False,
    ).mean()

    relative_strength = average_gain / average_loss
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
        100.0,
    )
    rsi = rsi.mask(
        (average_loss == 0) & (average_gain == 0),
        50.0,
    )

    return pd.DataFrame(
        {
            "close": close,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "rsi": rsi,
        },
        index=close.index,
    )


def calculate_trend_indicator_series(
    bars: list[OHLCVBar],
    config: TrendStrategyConfig,
) -> pd.DataFrame:
    """Causal fast and slow SMAs for the trend-following strategy."""
    if not bars:
        raise ValueError("At least one OHLCV bar is required.")

    timestamps = [bar.timestamp for bar in bars]

    if any(
        current <= previous
        for previous, current in zip(timestamps, timestamps[1:])
    ):
        raise ValueError("OHLCV timestamps must be strictly increasing.")

    close = pd.Series(
        [bar.close for bar in bars],
        index=pd.DatetimeIndex(timestamps),
        dtype="float64",
        name="close",
    )

    return pd.DataFrame(
        {
            "close": close,
            "sma_fast": close.rolling(
                window=config.fast_period,
                min_periods=config.fast_period,
            ).mean(),
            "sma_slow": close.rolling(
                window=config.slow_period,
                min_periods=config.slow_period,
            ).mean(),
        },
        index=close.index,
    )
