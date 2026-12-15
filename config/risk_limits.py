import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Central deterministic trading limits."""

    min_confidence: float = 0.65
    max_order_value: float = 500.0
    max_position_value: float = 1000.0
    quantity_precision: int = 6

    def __post_init__(self) -> None:
        for name, value in (
            ("min_confidence", self.min_confidence),
            ("max_order_value", self.max_order_value),
            ("max_position_value", self.max_position_value),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number.")

        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1.")

        if self.max_order_value <= 0:
            raise ValueError("max_order_value must be positive.")

        if self.max_position_value <= 0:
            raise ValueError("max_position_value must be positive.")

        if (
            isinstance(self.quantity_precision, bool)
            or not isinstance(self.quantity_precision, int)
            or self.quantity_precision < 0
        ):
            raise ValueError(
                "quantity_precision must be a non-negative integer."
            )


RISK_LIMITS = RiskLimits()


_PORTFOLIO_LIMIT_FIELDS = (
    "max_order_pct",
    "max_position_over_target",
    "max_order_value",
    "max_position_value",
)


@dataclass(frozen=True, slots=True)
class PortfolioRiskLimits:
    """Limits of the rebalancing bot: a share of the depot value, capped.

    An order may not exceed ``max_order_pct`` of the depot value, and a buy
    may not lift a position above its target weight plus
    ``max_position_over_target`` of the depot value. The fixed EUR values
    cap both, so a wrongly calculated depot value cannot inflate the limits.
    Only the rebalancing bot uses these; ``RISK_LIMITS`` stays the limit of
    the single-stock bot and the execution layer.
    """

    max_order_pct: float = 0.20
    max_position_over_target: float = 0.05
    max_order_value: float = 2500.0
    max_position_value: float = 5000.0
    quantity_precision: int = 6

    def __post_init__(self) -> None:
        for name in _PORTFOLIO_LIMIT_FIELDS:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number.")
        if self.max_order_pct > 1 or self.max_position_over_target > 1:
            raise ValueError(
                "max_order_pct and max_position_over_target must be at most 1."
            )
        if (
            isinstance(self.quantity_precision, bool)
            or not isinstance(self.quantity_precision, int)
            or self.quantity_precision < 0
        ):
            raise ValueError(
                "quantity_precision must be a non-negative integer."
            )

    def order_cap(self, equity: float) -> float:
        """Largest order for a depot worth ``equity``; 0 if it is unknown."""
        if not _usable_equity(equity):
            return 0.0
        return min(self.max_order_value, self.max_order_pct * equity)

    def position_cap(self, equity: float, target_weight: float) -> float:
        """Largest position value for ``target_weight``; 0 if unknown."""
        if not _usable_equity(equity) or not _usable_weight(target_weight):
            return 0.0
        return min(
            self.max_position_value,
            (target_weight + self.max_position_over_target) * equity,
        )


def _usable_equity(equity: float) -> bool:
    return (
        not isinstance(equity, bool)
        and isinstance(equity, (int, float))
        and math.isfinite(equity)
        and equity > 0
    )


def _usable_weight(weight: float) -> bool:
    return (
        not isinstance(weight, bool)
        and isinstance(weight, (int, float))
        and math.isfinite(weight)
        and 0 <= weight <= 1
    )


PORTFOLIO_RISK_LIMITS = PortfolioRiskLimits()
