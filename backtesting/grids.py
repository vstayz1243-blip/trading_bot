"""Parameter grids: candidate strategy configurations for optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

from backtesting.models import StrategyConfig, TrendStrategyConfig


def _validate_values(name: str, values: object, *, integer: bool) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{name} must be a non-empty tuple.")

    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{name} values must be numeric.")

        if integer:
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} values must be positive integers.")
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} values must be finite numbers.")

    if len(set(values)) != len(values):
        raise ValueError(f"{name} values must be unique.")


@dataclass(frozen=True, slots=True)
class ParameterGrid:
    """Candidate values for each StrategyConfig parameter."""

    sma_fast_periods: tuple[int, ...] = (10, 20)
    sma_slow_periods: tuple[int, ...] = (50,)
    rsi_periods: tuple[int, ...] = (14,)
    rsi_entry_levels: tuple[float, ...] = (30.0,)
    rsi_exit_levels: tuple[float, ...] = (70.0,)

    def __post_init__(self) -> None:
        _validate_values("sma_fast_periods", self.sma_fast_periods, integer=True)
        _validate_values("sma_slow_periods", self.sma_slow_periods, integer=True)
        _validate_values("rsi_periods", self.rsi_periods, integer=True)
        _validate_values("rsi_entry_levels", self.rsi_entry_levels, integer=False)
        _validate_values("rsi_exit_levels", self.rsi_exit_levels, integer=False)

        if not self.candidates():
            raise ValueError("The parameter grid contains no valid strategy.")

    def candidates(self) -> tuple[StrategyConfig, ...]:
        """Return all valid combinations in a deterministic order.

        Combinations that violate StrategyConfig invariants (for example a
        fast SMA that is not shorter than the slow SMA) are skipped.
        """
        combinations = product(
            self.sma_fast_periods,
            self.sma_slow_periods,
            self.rsi_periods,
            self.rsi_entry_levels,
            self.rsi_exit_levels,
        )
        configs: list[StrategyConfig] = []

        for fast, slow, rsi, entry, exit_level in combinations:
            if fast >= slow or not 0 < entry < exit_level < 100:
                continue
            configs.append(
                StrategyConfig(
                    sma_fast_period=fast,
                    sma_slow_period=slow,
                    rsi_period=rsi,
                    rsi_entry_level=float(entry),
                    rsi_exit_level=float(exit_level),
                )
            )

        return tuple(configs)


@dataclass(frozen=True, slots=True)
class TrendParameterGrid:
    """Candidate SMA periods for the trend-following strategy."""

    fast_periods: tuple[int, ...] = (20, 50)
    slow_periods: tuple[int, ...] = (100, 200)

    def __post_init__(self) -> None:
        _validate_values("fast_periods", self.fast_periods, integer=True)
        _validate_values("slow_periods", self.slow_periods, integer=True)

        if not self.candidates():
            raise ValueError("The parameter grid contains no valid strategy.")

    def candidates(self) -> tuple[TrendStrategyConfig, ...]:
        """Return all combinations with fast < slow, in deterministic order."""
        return tuple(
            TrendStrategyConfig(fast_period=fast, slow_period=slow)
            for fast, slow in product(self.fast_periods, self.slow_periods)
            if fast < slow
        )


AnyParameterGrid = ParameterGrid | TrendParameterGrid
PARAMETER_GRID_TYPES = (ParameterGrid, TrendParameterGrid)
