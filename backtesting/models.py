from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class Signal(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True, slots=True)
class OHLCVBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        values = (self.open, self.high, self.low, self.close, self.volume)

        if not all(isinstance(value, (int, float)) for value in values):
            raise TypeError("OHLCV values must be numeric.")

        if not all(
            value == value and abs(value) != float("inf")
            for value in values
        ):
            raise ValueError("OHLCV values must be finite.")

        if min(self.open, self.high, self.low, self.close) <= 0:
            raise ValueError("OHLC prices must be positive.")

        if self.volume < 0:
            raise ValueError("Volume cannot be negative.")

        if self.high < max(self.open, self.close, self.low):
            raise ValueError("High must be the highest candle price.")

        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Low must be the lowest candle price.")


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    sma_fast_period: int = 20
    sma_slow_period: int = 50
    rsi_period: int = 14
    rsi_entry_level: float = 30.0
    rsi_exit_level: float = 70.0

    def __post_init__(self) -> None:
        periods = (
            self.sma_fast_period,
            self.sma_slow_period,
            self.rsi_period,
        )

        if any(
            isinstance(period, bool)
            or not isinstance(period, int)
            or period < 1
            for period in periods
        ):
            raise ValueError("Indicator periods must be positive integers.")

        if self.sma_fast_period >= self.sma_slow_period:
            raise ValueError("Fast SMA period must be smaller than slow SMA.")

        if not 0 < self.rsi_entry_level < self.rsi_exit_level < 100:
            raise ValueError("RSI levels must satisfy 0 < entry < exit < 100.")


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005

    def __post_init__(self) -> None:
        if (
            not isinstance(self.initial_capital, (int, float))
            or isinstance(self.initial_capital, bool)
            or not 0 < self.initial_capital < float("inf")
        ):
            raise ValueError("Initial capital must be positive and finite.")

        for name, value in (
            ("fee_rate", self.fee_rate),
            ("slippage_rate", self.slippage_rate),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0 <= value < 1
                or value != value
                or abs(value) == float("inf")
            ):
                raise ValueError(f"{name} must be finite and between 0 and 1.")


@dataclass(frozen=True, slots=True)
class Trade:
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    entry_fee: float
    exit_fee: float
    pnl: float
    return_pct: float

    def __post_init__(self) -> None:
        if self.exit_time < self.entry_time:
            raise ValueError("Trade exit cannot precede entry.")

        if min(
            self.entry_price,
            self.exit_price,
            self.quantity,
        ) <= 0:
            raise ValueError("Trade prices and quantity must be positive.")

        if min(self.entry_fee, self.exit_fee) < 0:
            raise ValueError("Trade fees cannot be negative.")


@dataclass(frozen=True, slots=True)
class OpenPosition:
    entry_time: datetime
    entry_price: float
    quantity: float
    entry_fee: float
    market_price: float
    liquidation_value: float
    unrealized_pnl: float

    def __post_init__(self) -> None:
        if min(
            self.entry_price,
            self.quantity,
            self.market_price,
        ) <= 0:
            raise ValueError("Position prices and quantity must be positive.")

        if self.entry_fee < 0 or self.liquidation_value < 0:
            raise ValueError("Position fees and liquidation value cannot be negative.")


@dataclass(frozen=True, slots=True)
class BacktestResult:
    initial_capital: float
    final_capital: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    win_rate_pct: float
    total_trades: int
    trades: tuple[Trade, ...] = field(default_factory=tuple)
    equity_curve: tuple[float, ...] = field(default_factory=tuple)
    open_position: OpenPosition | None = None

    def __post_init__(self) -> None:
        if self.initial_capital <= 0 or self.final_capital < 0:
            raise ValueError("Invalid backtest capital.")

        if self.total_trades != len(self.trades):
            raise ValueError("total_trades must match the trades collection.")

        if any(value < 0 for value in self.equity_curve):
            raise ValueError("Equity values cannot be negative.")
