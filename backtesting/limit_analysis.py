"""How many daily runs a rebalance needs under given risk limits.

Pure, read-only analysis for choosing risk limits. The dry-run bot cuts
every planned order to ``max_order_value`` and every buy to the room below
``max_position_value``; with limits made for a single stock a portfolio
rebalance is then spread over several days, or never completes. This
module simulates that: each run plans the orders like
``backtesting.rebalance`` (sales of assets above the band back to target,
the cash buys the underweight assets), cuts them like the bot and assumes
the cut orders are filled at the run's prices. It counts the runs until
one run is no longer cut.

Simplifications: prices stay constant between runs, taxes are ignored
(they only reduce the cash of sales), and the plan is assumed due on every
run. Nothing here contacts a broker, submits an order or is used by the
bot; it is an aid for a human decision on the limits.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

# Same threshold as backtesting.rebalance: smaller orders are not placed.
MIN_ORDER_NOTIONAL = 1.0


@dataclass(frozen=True, slots=True)
class LimitDesign:
    """A candidate set of limits; every limit that is set applies.

    - ``max_order_value``: fixed EUR cap per order.
    - ``max_position_value``: fixed EUR cap per position (value at the
      last close, as in the bot).
    - ``max_order_pct``: cap per order as a share of the depot value.
    - ``max_position_over_target``: cap per position as its target weight
      plus this share of the depot value (for example the band plus a
      margin).

    With both a fixed and a percent cap the smaller one wins, so a fixed
    cap works as an absolute ceiling.
    """

    max_order_value: float | None = None
    max_position_value: float | None = None
    max_order_pct: float | None = None
    max_position_over_target: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_order_value",
            "max_position_value",
            "max_order_pct",
            "max_position_over_target",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number or None.")
        if self.max_order_pct is not None and self.max_order_pct > 1:
            raise ValueError("max_order_pct must be at most 1.")

    def order_cap(self, equity: float) -> float:
        caps = [math.inf]
        if self.max_order_value is not None:
            caps.append(self.max_order_value)
        if self.max_order_pct is not None:
            caps.append(self.max_order_pct * equity)
        return min(caps)

    def position_cap(self, equity: float, target_weight: float) -> float:
        caps = [math.inf]
        if self.max_position_value is not None:
            caps.append(self.max_position_value)
        if self.max_position_over_target is not None:
            caps.append((target_weight + self.max_position_over_target) * equity)
        return min(caps)


@dataclass(frozen=True, slots=True)
class RunResult:
    run: int
    equity: float
    planned: float  # sum of planned order notionals
    executed: float  # sum of notionals after the limits
    limited_orders: int


@dataclass(frozen=True, slots=True)
class LimitAnalysis:
    runs_needed: int | None  # None: the rebalance never completes
    runs: tuple[RunResult, ...]
    reason: str
    final_values: Mapping[str, float]
    final_cash: float


def runs_to_complete(
    values: Mapping[str, float],
    cash: float,
    weights: Mapping[str, float],
    design: LimitDesign,
    *,
    band: float = 0.03,
    invest_cash: bool = True,
    slippage_rate: float = 0.0,
    fee_rate: float = 0.0,
    max_runs: int = 100,
) -> LimitAnalysis:
    """Simulate daily runs until a run's plan is no longer cut.

    ``values`` are the position values at the last close, ``cash`` the
    free cash; ``weights`` must name the same assets. Returns 0 runs when
    nothing is to be traded and ``runs_needed=None`` when the limits stop
    the rebalance for good (a run executes nothing, or ``max_runs`` is
    reached).
    """
    if set(values) - set(weights):
        raise ValueError("values name assets without a target weight.")
    if any(not 0 <= w <= 1 for w in weights.values()) or sum(weights.values()) > 1 + 1e-9:
        raise ValueError("weights must be in [0, 1] and sum to at most 1.")
    if any(v < 0 for v in values.values()) or cash < 0:
        raise ValueError("values and cash must be non-negative.")
    if not 0 <= band < 1:
        raise ValueError("band must be in [0, 1).")
    if isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1:
        raise ValueError("max_runs must be a positive integer.")

    values = {asset: float(values.get(asset, 0.0)) for asset in weights}
    cash = float(cash)
    runs: list[RunResult] = []

    for run in range(1, max_runs + 1):
        equity = cash + sum(values.values())
        if equity <= 0:
            raise ValueError("The portfolio has no value to rebalance.")
        deviation = {a: values[a] / equity - weights[a] for a in weights}
        order_cap = design.order_cap(equity)

        # Plan: sales of drifted overweight assets back to target.
        sells = {
            a: d * equity
            for a, d in deviation.items()
            if d > band and d * equity >= MIN_ORDER_NOTIONAL
        }
        plan_cash = cash + sum(n * (1 - slippage_rate) * (1 - fee_rate) for n in sells.values())
        investing = invest_cash and cash >= MIN_ORDER_NOTIONAL
        wanted = {
            a: -d * equity
            for a, d in deviation.items()
            if d < 0 and (investing or -d > band)
        }
        needed = sum(n * (1 + fee_rate) for n in wanted.values())
        scale = min(1.0, max(plan_cash, 0.0) / needed) if needed > 0 else 1.0
        buys = {a: n * scale for a, n in wanted.items() if n * scale >= MIN_ORDER_NOTIONAL}

        if not sells and not buys:
            if not runs:
                return LimitAnalysis(0, (), "Nothing to trade.", values, cash)
            return LimitAnalysis(
                len(runs),
                tuple(runs),
                "What the cut runs left is too small to trade.",
                values,
                cash,
            )

        # The bot's cut: sales first, then buys within the cash they free.
        limited = 0
        executed = 0.0
        for asset, notional in sells.items():
            cut = min(notional, order_cap)
            limited += cut < notional - 1e-9
            proceeds = cut * (1 - slippage_rate)  # sale notional at the bid
            cash += proceeds * (1 - fee_rate)
            values[asset] -= cut
            executed += proceeds
        capped = {}
        for asset, notional in buys.items():
            room = max(design.position_cap(equity, weights[asset]) - values[asset], 0.0)
            cut = min(notional, order_cap, room)
            limited += cut < notional - 1e-9
            capped[asset] = cut
        cost = sum(n * (1 + fee_rate) for n in capped.values())
        budget_scale = min(1.0, cash / cost) if cost > 0 else 1.0
        for asset, notional in capped.items():
            notional *= budget_scale
            cash -= notional * (1 + fee_rate)
            values[asset] += notional / (1 + slippage_rate)
            executed += notional
        cash = max(cash, 0.0)

        planned = sum(sells.values()) * (1 - slippage_rate) + sum(buys.values())
        runs.append(RunResult(run, equity, planned, executed, limited))
        if limited == 0:
            return LimitAnalysis(
                run, tuple(runs), "The plan of this run was not cut.", values, cash
            )
        if executed < MIN_ORDER_NOTIONAL:
            return LimitAnalysis(
                None,
                tuple(runs),
                "The limits block every remaining order; the rebalance never completes.",
                values,
                cash,
            )

    return LimitAnalysis(
        None, tuple(runs), f"Still cut after {max_runs} runs.", values, cash
    )
