"""Read-only rebalancing plan for an always-invested portfolio.

The backtests favour holding a diversified portfolio and rebalancing
rarely: once a year, and then only assets that drifted more than a band
(``RebalanceRule``). This module applies that rule to holdings typed in by
hand and the last common close of verified snapshots, and estimates the
orders and, optionally, the tax each sale would cost.

Nothing here contacts a broker or submits an order; the plan is an
estimate at the last close. Holdings are lots (quantity, unit cost incl.
fees, purchase date), because the tax of a sale depends on which lots it
consumes (FIFO).

The rule:

- The plan is *due* when at least ``every_days`` have passed since the last
  rebalance (or none is known), or always when ``every_days`` is 0.
- When due, every asset whose value differs from its target by more than
  ``band`` of the equity is traded back to its target. Smaller deviations
  are left alone.
- With ``sells=False`` nothing is sold: available cash buys the
  underweight assets, which defers tax.
- A ``contribution`` (savings plan deposit) is added to the cash and buys
  the underweight assets in proportion to their shortfall, even when the
  rebalancing is not due; this matches the backtest's savings plan. With
  ``invest_cash`` the cash already in the account (for example a deposit
  entered in the holdings file) is invested the same way.
- Buys are scaled down to the cash available after the sales, their fees
  and their estimated tax, so the plan never borrows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.portfolio import align_bars
from backtesting.signals import STALE_AFTER_DAYS
from backtesting.taxes import TaxAccount, TaxConfig

# Orders below this notional are not worth placing.
MIN_ORDER_NOTIONAL = 1.0


@dataclass(frozen=True, slots=True)
class Lot:
    quantity: float
    unit_cost: float
    bought: date | None = None

    def __post_init__(self) -> None:
        for name in ("quantity", "unit_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"lot {name} must be positive.")
        if self.bought is not None and not isinstance(self.bought, date):
            raise TypeError("bought must be a date or None.")


@dataclass(frozen=True, slots=True)
class Holdings:
    cash: float
    lots: Mapping[str, Sequence[Lot]] = field(default_factory=dict)
    last_rebalance: date | None = None
    # Tax state of the current year, as the broker shows it: the allowance
    # used, the loss carried forward and the taxable income above the
    # allowance already taxed this year (a later loss refunds its tax).
    allowance_used: float = 0.0
    loss_pot: float = 0.0
    taxed_income: float = 0.0

    def __post_init__(self) -> None:
        for name in ("cash", "allowance_used", "loss_pot", "taxed_income"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number.")
        lots = {}
        for asset, asset_lots in self.lots.items():
            asset_lots = tuple(asset_lots)
            if not all(isinstance(lot, Lot) for lot in asset_lots):
                raise TypeError("lots must map assets to Lot sequences.")
            lots[asset] = asset_lots
        object.__setattr__(self, "lots", lots)
        if self.last_rebalance is not None and not isinstance(self.last_rebalance, date):
            raise TypeError("last_rebalance must be a date or None.")

    def quantity(self, asset: str) -> float:
        return sum(lot.quantity for lot in self.lots.get(asset, ()))


@dataclass(frozen=True, slots=True)
class RebalanceRule:
    band: float = 0.03
    every_days: int = 365
    sells: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.band, bool) or not isinstance(self.band, (int, float)) or not 0 <= self.band < 1:
            raise ValueError("band must be in [0, 1).")
        if isinstance(self.every_days, bool) or not isinstance(self.every_days, int) or self.every_days < 0:
            raise ValueError("every_days must be a non-negative integer.")
        if not isinstance(self.sells, bool):
            raise TypeError("sells must be a bool.")


@dataclass(frozen=True, slots=True)
class AssetRow:
    asset: str
    quantity: float
    price: float
    value: float
    weight: float
    target_weight: float
    deviation: float
    unrealised_gain: float


@dataclass(frozen=True, slots=True)
class PlannedOrder:
    side: str
    asset: str
    quantity: float
    price: float
    notional: float
    fee: float
    estimated_tax: float


@dataclass(frozen=True, slots=True)
class RebalancePlan:
    as_of: datetime
    equity: float
    cash: float
    due: bool
    reason: str
    rule: RebalanceRule
    rows: tuple[AssetRow, ...]
    orders: tuple[PlannedOrder, ...]
    estimated_tax: float
    cash_after: float
    stale: bool
    orders_submitted: bool = False
    contribution: float = 0.0


def build_rebalance_plan(
    assets: Mapping[str, Sequence[OHLCVBar]],
    holdings: Holdings,
    weights: Mapping[str, float],
    rule: RebalanceRule | None = None,
    backtest_config: BacktestConfig | None = None,
    tax_config: TaxConfig | None = None,
    *,
    now: datetime | None = None,
    contribution: float = 0.0,
    invest_cash: bool = False,
) -> RebalancePlan:
    """Plan the rebalancing at the last common close of ``assets``."""
    if (
        isinstance(contribution, bool)
        or not isinstance(contribution, (int, float))
        or not contribution >= 0
        or contribution == float("inf")
    ):
        raise ValueError("contribution must be a non-negative number.")
    contribution = float(contribution)
    if not isinstance(invest_cash, bool):
        raise TypeError("invest_cash must be a bool.")
    rule = rule or RebalanceRule()
    backtest_config = backtest_config or BacktestConfig()
    if not isinstance(holdings, Holdings):
        raise TypeError("holdings must be Holdings.")
    if not isinstance(rule, RebalanceRule):
        raise TypeError("rule must be a RebalanceRule.")
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")

    timestamps, aligned = align_bars(assets)
    names = tuple(aligned)
    if set(weights) != set(names):
        raise ValueError("weights must name exactly the snapshot assets.")
    if any(not 0 <= weight <= 1 for weight in weights.values()) or sum(weights.values()) > 1 + 1e-9:
        raise ValueError("weights must be in [0, 1] and sum to at most 1.")
    unknown = set(holdings.lots) - set(names)
    if unknown:
        raise ValueError(f"holdings name assets without a snapshot: {sorted(unknown)}.")

    as_of = timestamps[-1]
    prices = {asset: aligned[asset][-1].close for asset in names}
    fee_rate = backtest_config.fee_rate
    slippage = backtest_config.slippage_rate

    values = {asset: holdings.quantity(asset) * prices[asset] for asset in names}
    start_cash = holdings.cash + contribution
    equity = start_cash + sum(values.values())
    if equity <= 0:
        raise ValueError("The portfolio has no value to rebalance.")

    rows = []
    for asset in names:
        cost = sum(lot.quantity * lot.unit_cost for lot in holdings.lots.get(asset, ()))
        rows.append(
            AssetRow(
                asset=asset,
                quantity=holdings.quantity(asset),
                price=prices[asset],
                value=values[asset],
                weight=values[asset] / equity,
                target_weight=float(weights[asset]),
                deviation=values[asset] / equity - weights[asset],
                unrealised_gain=values[asset] - cost,
            )
        )

    now = now or datetime.now(timezone.utc)
    reference = as_of if as_of.tzinfo is not None else as_of.replace(tzinfo=timezone.utc)
    stale = (now - reference).days > STALE_AFTER_DAYS

    days_since = (
        None
        if holdings.last_rebalance is None
        else (as_of.date() - holdings.last_rebalance).days
    )
    due = rule.every_days == 0 or days_since is None or days_since >= rule.every_days
    not_due_reason = (
        f"Not due: {days_since} days since the last rebalance, "
        f"the rule waits {rule.every_days}."
    )
    investing = contribution > 0 or (
        invest_cash and holdings.cash >= MIN_ORDER_NOTIONAL
    )
    if not due and not investing:
        return RebalancePlan(
            as_of, equity, holdings.cash, False, not_due_reason, rule, tuple(rows), (),
            0.0, holdings.cash, stale,
        )

    selling = due and rule.sells
    account = _tax_account(holdings, tax_config, as_of) if selling else None
    drifted = [row for row in rows if abs(row.deviation) > rule.band]
    orders: list[PlannedOrder] = []
    cash = start_cash
    total_tax = 0.0

    if selling:
        for row in drifted:
            if row.deviation <= 0:
                continue
            price = row.price * (1 - slippage)
            quantity = min(row.deviation * equity / row.price, row.quantity)
            notional = quantity * price
            if notional < MIN_ORDER_NOTIONAL:
                continue
            fee = notional * fee_rate
            tax = account.sell(row.asset, quantity, notional - fee, as_of) if account else 0.0
            cash += notional - fee - tax
            total_tax += tax
            orders.append(PlannedOrder("SELL", row.asset, quantity, price, notional, fee, tax))

    budget = max(cash, 0.0)
    if selling and not investing:
        # Back to target, only the assets outside the band.
        wanted = {r.asset: -r.deviation * equity for r in drifted if r.deviation < 0}
    else:
        # Cash (and the deposit) buys every underweight asset, whatever the band.
        wanted = {r.asset: -r.deviation * equity for r in rows if r.deviation < 0}
    # Scaled down to the money available, in proportion to the shortfall.
    needed = sum(amount * (1 + fee_rate) for amount in wanted.values())
    scale = min(1.0, budget / needed) if needed > 0 else 1.0
    amounts = {asset: amount * scale for asset, amount in wanted.items()}
    for asset, notional in amounts.items():
        if notional < MIN_ORDER_NOTIONAL:
            continue
        fee = notional * fee_rate
        price = prices[asset] * (1 + slippage)
        cash -= notional + fee
        orders.append(PlannedOrder("BUY", asset, notional / price, price, notional, fee, 0.0))

    if not due:
        reason = (
            f"{not_due_reason} The cash and deposit buy the underweight assets."
            if orders
            else f"{not_due_reason} The cash is too small to buy anything."
        )
    elif not rule.sells:
        reason = (
            "Due: cash buys the underweight assets; nothing is sold."
            if orders
            else "Due, but there is no cash to buy underweight assets."
        )
    elif not drifted:
        reason = f"Due, but no asset deviates more than {rule.band:.1%} from its target."
    elif not orders:
        reason = "Due, but the deviations are too small to trade or no cash is available."
    else:
        reason = (
            f"Due: {len(drifted)} asset(s) deviate more than {rule.band:.1%} "
            "from their targets."
        )
    return RebalancePlan(
        as_of=as_of,
        equity=equity,
        cash=holdings.cash,
        due=due,
        reason=reason,
        rule=rule,
        rows=tuple(rows),
        orders=tuple(orders),
        estimated_tax=total_tax,
        cash_after=cash,
        stale=stale,
        contribution=contribution,
    )


def _tax_account(
    holdings: Holdings, tax_config: TaxConfig | None, as_of: datetime
) -> TaxAccount | None:
    if tax_config is None:
        return None
    account = TaxAccount(tax_config)
    for asset, lots in holdings.lots.items():
        for lot in lots:
            bought = (
                datetime.combine(lot.bought, datetime.min.time()) if lot.bought else None
            )
            account.buy(asset, lot.quantity, lot.quantity * lot.unit_cost, bought)
    account.year = as_of.year
    account.allowance_used = min(holdings.allowance_used, tax_config.allowance)
    account.loss_pot = holdings.loss_pot
    account.taxed_income = holdings.taxed_income
    return account


def load_holdings_file(path: str | Path) -> Holdings:
    """Read holdings typed into a JSON file by hand.

    Format: ``{"cash": 0, "last_rebalance": "2025-12-15", "allowance_used":
    0, "loss_pot": 0, "taxed_income": 0, "lots": {"SPY": [{"quantity": 10, "unit_cost": 450.0,
    "bought": "2023-02-01"}]}}``; asset names are upper-cased.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read holdings file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("The holdings file must contain a JSON object.")

    def day(value):
        return None if value in (None, "") else date.fromisoformat(value)

    try:
        lots = {
            asset.strip().upper(): [
                Lot(
                    quantity=float(lot["quantity"]),
                    unit_cost=float(lot["unit_cost"]),
                    bought=day(lot.get("bought")),
                )
                for lot in asset_lots
            ]
            for asset, asset_lots in (data.get("lots") or {}).items()
        }
        return Holdings(
            cash=float(data.get("cash", 0.0)),
            lots=lots,
            last_rebalance=day(data.get("last_rebalance")),
            allowance_used=float(data.get("allowance_used", 0.0)),
            loss_pot=float(data.get("loss_pot", 0.0)),
            taxed_income=float(data.get("taxed_income", 0.0)),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid holdings file {path}: {exc}") from exc
