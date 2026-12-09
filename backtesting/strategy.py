from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from backtesting.indicators import (
    calculate_indicator_series,
    calculate_trend_indicator_series,
)

from backtesting.models import OHLCVBar, Signal, StrategyConfig, TrendStrategyConfig


class SMARsiStrategy:
    """Deterministic long-only SMA/RSI trading strategy."""

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or StrategyConfig()

    def calculate_indicators(self, bars: Sequence[OHLCVBar]) -> pd.DataFrame:
        return calculate_indicator_series(list(bars), self.config)

    def generate_signals(
        self,
        indicators: pd.DataFrame,
    ) -> pd.Series:
        required = {"sma_fast", "sma_slow", "rsi"}

        if not required.issubset(indicators.columns):
            missing = required - set(indicators.columns)
            raise ValueError(f"Missing indicator columns: {sorted(missing)}")

        signals = pd.Series(
            "HOLD",
            index=indicators.index,
            dtype="object",
            name="signal",
        )

        previous_rsi = indicators["rsi"].shift(1)
        current_rsi = indicators["rsi"]

        trend_bullish = indicators["sma_fast"] > indicators["sma_slow"]
        trend_bearish = indicators["sma_fast"] < indicators["sma_slow"]

        entry = (
            trend_bullish
            & (previous_rsi <= self.config.rsi_entry_level)
            & (current_rsi > self.config.rsi_entry_level)
        )

        rsi_exit = (
            (previous_rsi <= self.config.rsi_exit_level)
            & (current_rsi > self.config.rsi_exit_level)
        )

        exit_signal = trend_bearish | rsi_exit

        signals.loc[entry.fillna(False)] = "BUY"
        signals.loc[exit_signal.fillna(False)] = "SELL"

        return signals


class SMACrossoverStrategy:
    """Deterministic long-only SMA crossover trend follower.

    The signal reflects the trend state: BUY while the fast SMA is above the
    slow SMA, SELL while it is below, HOLD during indicator warm-up or when
    both are equal. The engine ignores BUY while a position is open, so the
    strategy stays invested for the whole uptrend. After a stop-loss exit it
    re-enters on the next bar if the trend is still up.
    """

    def __init__(self, config: TrendStrategyConfig | None = None):
        self.config = config or TrendStrategyConfig()

    def calculate_indicators(self, bars: Sequence[OHLCVBar]) -> pd.DataFrame:
        return calculate_trend_indicator_series(list(bars), self.config)

    def generate_signals(self, indicators: pd.DataFrame) -> pd.Series:
        required = {"sma_fast", "sma_slow"}

        if not required.issubset(indicators.columns):
            missing = required - set(indicators.columns)
            raise ValueError(f"Missing indicator columns: {sorted(missing)}")

        signals = pd.Series(
            "HOLD",
            index=indicators.index,
            dtype="object",
            name="signal",
        )
        signals.loc[(indicators["sma_fast"] > indicators["sma_slow"]).fillna(False)] = "BUY"
        signals.loc[(indicators["sma_fast"] < indicators["sma_slow"]).fillna(False)] = "SELL"
        return signals
