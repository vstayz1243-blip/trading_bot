"""Registry of the backtesting strategies.

Each strategy is described once by a StrategySpec: its name, config type,
parameter-grid type and signal generator. The engine, the optimizers, the
reports and the CLI look strategies up here instead of branching on types,
so adding a strategy means adding one spec (plus its config, grid and
signal class) rather than editing every consumer.

Strategies are analysis-only. Nothing here talks to a broker.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Protocol

import pandas as pd

from backtesting.grids import ParameterGrid, TrendParameterGrid
from backtesting.models import OHLCVBar, StrategyConfig, TrendStrategyConfig
from backtesting.strategy import SMACrossoverStrategy, SMARsiStrategy


class Strategy(Protocol):
    """What the engine needs from a strategy: causal indicators and signals."""

    def calculate_indicators(self, bars: list[OHLCVBar]) -> pd.DataFrame: ...

    def generate_signals(self, indicators: pd.DataFrame) -> pd.Series: ...


@dataclass(frozen=True, slots=True)
class StrategySpec:
    name: str
    description: str
    config_type: type
    grid_type: type
    strategy_type: type

    def create(self, config: Any) -> Strategy:
        if not isinstance(config, self.config_type):
            raise TypeError(
                f"{self.name} needs a {self.config_type.__name__}, "
                f"got {type(config).__name__}."
            )
        return self.strategy_type(config)


STRATEGIES: dict[str, StrategySpec] = {
    spec.name: spec
    for spec in (
        StrategySpec(
            name="sma_rsi",
            description=(
                "Enters on an RSI cross above the entry level in a bullish "
                "SMA trend; exits on a bearish trend or RSI exit cross."
            ),
            config_type=StrategyConfig,
            grid_type=ParameterGrid,
            strategy_type=SMARsiStrategy,
        ),
        StrategySpec(
            name="sma_crossover",
            description=(
                "Trend follower: holds while the fast SMA is above the slow "
                "SMA, exits when it falls below."
            ),
            config_type=TrendStrategyConfig,
            grid_type=TrendParameterGrid,
            strategy_type=SMACrossoverStrategy,
        ),
    )
}
DEFAULT_STRATEGY = "sma_rsi"
STRATEGY_NAMES = tuple(STRATEGIES)


def get_strategy_spec(name: str) -> StrategySpec:
    try:
        return STRATEGIES[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown strategy {name!r}; choose one of {list(STRATEGIES)}."
        ) from None


def spec_for_config(config: object) -> StrategySpec:
    for spec in STRATEGIES.values():
        if isinstance(config, spec.config_type):
            return spec
    raise TypeError(
        "strategy_config must be one of "
        + ", ".join(spec.config_type.__name__ for spec in STRATEGIES.values())
        + "."
    )


def spec_for_grid(grid: object) -> StrategySpec:
    for spec in STRATEGIES.values():
        if isinstance(grid, spec.grid_type):
            return spec
    raise TypeError(
        "parameter_grid must be one of "
        + ", ".join(spec.grid_type.__name__ for spec in STRATEGIES.values())
        + "."
    )


def create_strategy(config: object) -> Strategy:
    return spec_for_config(config).create(config)


# --- serialization --------------------------------------------------------


def strategy_config_to_dict(config: object) -> dict[str, Any]:
    spec = spec_for_config(config)
    return {
        "strategy": spec.name,
        **{item.name: getattr(config, item.name) for item in fields(config)},
    }


def strategy_config_from_dict(data: Mapping[str, Any]) -> Any:
    """Rebuild a strategy config, e.g. a report's best configuration.

    Reports written before the strategy name was recorded hold SMA/RSI
    configurations, so a missing "strategy" key means "sma_rsi".
    """
    if not isinstance(data, Mapping):
        raise ValueError("A strategy configuration must be a JSON object.")

    spec = get_strategy_spec(data.get("strategy", DEFAULT_STRATEGY))
    names = {item.name for item in fields(spec.config_type)}
    values = {key: value for key, value in data.items() if key != "strategy"}

    unknown = set(values) - names
    if unknown:
        raise ValueError(
            f"Unknown {spec.name} parameters: {sorted(unknown)}."
        )
    return spec.config_type(**_restore_numbers(spec.config_type, values))


def parameter_grid_to_dict(grid: object) -> dict[str, Any]:
    spec = spec_for_grid(grid)
    return {
        "strategy": spec.name,
        **{item.name: list(getattr(grid, item.name)) for item in fields(grid)},
    }


def parameter_grid_from_dict(data: Mapping[str, Any]) -> Any:
    if not isinstance(data, Mapping):
        raise ValueError("A parameter grid must be a JSON object.")

    spec = get_strategy_spec(data.get("strategy", DEFAULT_STRATEGY))
    names = {item.name for item in fields(spec.grid_type)}
    values = {key: value for key, value in data.items() if key != "strategy"}

    unknown = set(values) - names
    if unknown:
        raise ValueError(f"Unknown {spec.name} grid fields: {sorted(unknown)}.")
    if any(not isinstance(value, list) for value in values.values()):
        raise ValueError("Parameter grid values must be lists.")
    return spec.grid_type(**{key: tuple(value) for key, value in values.items()})


def _restore_numbers(config_type: type, values: dict[str, Any]) -> dict[str, Any]:
    # JSON keeps 30.0 as 30.0 but hand-written files may use 30 for a float
    # field; convert integral numbers for float fields so equality holds.
    float_fields = {
        item.name
        for item in fields(config_type)
        if item.type in ("float", float)
    }
    restored = {}
    for key, value in values.items():
        if (
            key in float_fields
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key} must be finite.")
        restored[key] = value
    return restored
