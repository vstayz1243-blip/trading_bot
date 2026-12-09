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

    @property
    def strategy_name(self) -> str:
        return "sma_rsi"

    @property
    def lookback_bars(self) -> int:
        """Bars needed before every indicator of this config is defined."""
        return max(self.sma_slow_period, self.rsi_period + 1)


@dataclass(frozen=True, slots=True)
class TrendStrategyConfig:
    """Long-only SMA crossover trend follower.

    Holds a position while the fast SMA is above the slow SMA and exits
    when it falls below.
    """

    fast_period: int = 50
    slow_period: int = 200

    def __post_init__(self) -> None:
        if any(
            isinstance(period, bool)
            or not isinstance(period, int)
            or period < 1
            for period in (self.fast_period, self.slow_period)
        ):
            raise ValueError("SMA periods must be positive integers.")

        if self.fast_period >= self.slow_period:
            raise ValueError("Fast SMA period must be smaller than slow SMA.")

    @property
    def strategy_name(self) -> str:
        return "sma_crossover"

    @property
    def lookback_bars(self) -> int:
        """Bars needed before every indicator of this config is defined."""
        return self.slow_period


AnyStrategyConfig = StrategyConfig | TrendStrategyConfig
STRATEGY_CONFIG_TYPES = (StrategyConfig, TrendStrategyConfig)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005
    # Optional live-like limits. None keeps the historical all-in behaviour.
    max_order_value: float | None = None
    max_position_value: float | None = None
    stop_loss_pct: float | None = None
    # Annual interest earned on uninvested cash (e.g. 0.02 for 2 % p.a.),
    # compounded over calendar time between bars. 0 keeps cash idle.
    cash_rate: float = 0.0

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

        for name, value in (
            ("max_order_value", self.max_order_value),
            ("max_position_value", self.max_position_value),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value < float("inf")
            ):
                raise ValueError(f"{name} must be positive and finite or None.")

        if self.stop_loss_pct is not None and (
            isinstance(self.stop_loss_pct, bool)
            or not isinstance(self.stop_loss_pct, (int, float))
            or not 0 < self.stop_loss_pct < 1
        ):
            raise ValueError("stop_loss_pct must be between 0 and 1 or None.")

        if (
            isinstance(self.cash_rate, bool)
            or not isinstance(self.cash_rate, (int, float))
            or not 0 <= self.cash_rate < 1
        ):
            raise ValueError("cash_rate must be between 0 (inclusive) and 1.")

    def cash_growth(self, start: datetime, end: datetime) -> float:
        """Growth factor of cash held from ``start`` to ``end``."""
        if self.cash_rate == 0:
            return 1.0
        years = (end - start).total_seconds() / (365.25 * 24 * 3600)
        return (1.0 + self.cash_rate) ** max(years, 0.0)

    @property
    def max_entry_notional(self) -> float | None:
        """Largest entry notional (excluding fees) the limits allow."""
        limits = [
            value
            for value in (self.max_order_value, self.max_position_value)
            if value is not None
        ]
        return min(limits) if limits else None


TRADE_EXIT_REASONS = frozenset({"signal", "stop_loss"})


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
    exit_reason: str = "signal"

    def __post_init__(self) -> None:
        if self.exit_reason not in TRADE_EXIT_REASONS:
            raise ValueError(
                f"exit_reason must be one of {sorted(TRADE_EXIT_REASONS)}."
            )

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
