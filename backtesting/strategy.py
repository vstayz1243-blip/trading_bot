from __future__ import annotations

import pandas as pd

from backtesting.models import Signal, StrategyConfig


class SMARsiStrategy:
    """Deterministic long-only SMA/RSI trading strategy."""

    def __init__(self, config: StrategyConfig | None = None):
        self.config = config or StrategyConfig()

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
