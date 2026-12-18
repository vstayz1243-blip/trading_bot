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
  and their estimated tax, so the plan never borrows. With
  ``buys="most_underweight"`` the money fills the largest shortfall first
  (down to the level of the next one) instead of every shortfall in
  proportion. Orders below ``min_order`` are skipped; their cash stays.

Tax-aware mode (opt-in with ``hard_band``):

- When due, the cash and the deposit first buy the underweight assets.
- Only an asset that, after those buys, still deviates more than
  ``hard_band`` from its target causes a sale: an asset above it is sold
  back to its target; an asset below it is funded by selling the
  overweight assets with the lowest taxable gain per euro sold first (a
  loss first). Lots cannot be chosen: German brokers sell FIFO, so the
  ranking is by asset and the gain is that of the oldest lots.
- The tax estimate uses the allowance still left this year
  (``Holdings.allowance_used``; reset when ``Holdings.tax_year`` is an
  earlier year) and the partial exemption of each asset.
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
BUY_ALLOCATIONS = ("proportional", "most_underweight")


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
    # Calendar year ``allowance_used`` and ``taxed_income`` belong to; None
    # means the year of the plan. An earlier year resets both to 0.
    tax_year: int | None = None

    def __post_init__(self) -> None:
        if self.tax_year is not None and (
            isinstance(self.tax_year, bool) or not isinstance(self.tax_year, int)
        ):
            raise TypeError("tax_year must be a year or None.")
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
    # Tax-aware mode: cash buys first, then sell only what still deviates
    # more than this. None keeps the plain band rule.
    hard_band: float | None = None
    # Smallest order worth placing; smaller ones are skipped, the cash stays.
    min_order: float = MIN_ORDER_NOTIONAL
    # How cash is split over the underweight assets: "proportional" to the
    # shortfall, or "most_underweight" first.
    buys: str = "proportional"

    def __post_init__(self) -> None:
        if isinstance(self.band, bool) or not isinstance(self.band, (int, float)) or not 0 <= self.band < 1:
            raise ValueError("band must be in [0, 1).")
        if self.hard_band is not None and (
            isinstance(self.hard_band, bool)
            or not isinstance(self.hard_band, (int, float))
            or not self.band <= self.hard_band < 1
        ):
            raise ValueError("hard_band must be in [band, 1) or None.")
        if (
            isinstance(self.min_order, bool)
            or not isinstance(self.min_order, (int, float))
            or not 0 < self.min_order < float("inf")
        ):
            raise ValueError("min_order must be a positive number.")
        if self.buys not in BUY_ALLOCATIONS:
            raise ValueError(f"buys must be one of {', '.join(BUY_ALLOCATIONS)}.")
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
    # Taxable gain (FIFO, after the partial exemption) a sale realises.
    realised_gain: float = 0.0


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
    # Allowance of the year already used before and still left after the
    # planned sales; None without a tax configuration.
    allowance_used: float | None = None
    allowance_left: float | None = None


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
    allowance_used = _allowance_used(holdings, tax_config, as_of)
    investing = contribution > 0 or (
        invest_cash and holdings.cash >= rule.min_order
    )
    if not due and not investing:
        return RebalancePlan(
            as_of, equity, holdings.cash, False, not_due_reason, rule, tuple(rows), (),
            0.0, holdings.cash, stale,
            allowance_used=allowance_used,
            allowance_left=_allowance_left(tax_config, allowance_used),
        )

    selling = due and rule.sells
    account = _tax_account(holdings, tax_config, as_of) if selling else None
    drifted = [row for row in rows if abs(row.deviation) > rule.band]
    orders: list[PlannedOrder] = []
    cash = start_cash
    total_tax = 0.0
    forced: list[str] = []

    if selling and rule.hard_band is not None:
        orders, cash, total_tax, forced = _tax_aware_orders(
            rows, prices, equity, cash, rule, backtest_config, account, holdings, tax_config, as_of
        )
    else:
        if selling:
            for row in drifted:
                if row.deviation <= 0:
                    continue
                price = row.price * (1 - slippage)
                quantity = min(row.deviation * equity / row.price, row.quantity)
                notional = quantity * price
                if notional < rule.min_order:
                    continue
                fee = notional * fee_rate
                gain = _taxable_gain(holdings, tax_config, row.asset, quantity, notional - fee)
                tax = account.sell(row.asset, quantity, notional - fee, as_of) if account else 0.0
                cash += notional - fee - tax
                total_tax += tax
                orders.append(
                    PlannedOrder("SELL", row.asset, quantity, price, notional, fee, tax, gain)
                )

        budget = max(cash, 0.0)
        if selling and not investing:
            # Back to target, only the assets outside the band.
            wanted = {r.asset: -r.deviation * equity for r in drifted if r.deviation < 0}
        else:
            # Cash (and the deposit) buys every underweight asset, whatever the band.
            wanted = {r.asset: -r.deviation * equity for r in rows if r.deviation < 0}
        amounts = _allocate(wanted, budget, fee_rate, rule.buys)
        for asset, notional in amounts.items():
            if notional < rule.min_order:
                continue
            cash -= notional * (1 + fee_rate)
            orders.append(_buy_order(asset, notional, prices[asset], fee_rate, slippage))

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
    elif rule.hard_band is not None:
        if forced:
            reason = (
                f"Due (tax-aware): after the cash buys {len(forced)} asset(s) still "
                f"deviate more than {rule.hard_band:.1%}; sales with the lowest "
                "taxable gain per euro come first."
            )
        elif orders:
            reason = (
                "Due (tax-aware): cash buys the underweight assets; nothing is sold, "
                f"because no asset deviates more than {rule.hard_band:.1%} after the buys."
            )
        else:
            reason = (
                f"Due (tax-aware), but no asset deviates more than {rule.hard_band:.1%} "
                "and there is no cash to buy underweight assets."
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
    allowance_after = account.allowance_used if account is not None else allowance_used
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
        allowance_used=allowance_used,
        allowance_left=_allowance_left(tax_config, allowance_after),
    )


def _allocate(
    shortfalls: Mapping[str, float],
    budget: float,
    fee_rate: float,
    method: str = "proportional",
) -> dict[str, float]:
    """Split ``budget`` (fees included) over ``shortfalls``, at most each one.

    When the money is short, ``proportional`` scales every shortfall down by
    the same factor; ``most_underweight`` fills the largest shortfall first
    until it is as small as the next one, then both, and so on (water
    filling), so the most underweight assets get the money.
    """
    budget = max(budget, 0.0)
    needed = sum(amount * (1 + fee_rate) for amount in shortfalls.values())
    if needed <= budget or needed <= 0:
        return dict(shortfalls)
    if method == "proportional":
        scale = budget / needed
        return {asset: amount * scale for asset, amount in shortfalls.items()}
    # Water filling: every asset ends at most ``level`` short of its target.
    money = budget / (1 + fee_rate)
    ordered = sorted(shortfalls.values(), reverse=True)
    level = 0.0
    for count in range(1, len(ordered) + 1):
        level = (sum(ordered[:count]) - money) / count
        if count == len(ordered) or level >= ordered[count]:
            break
    return {asset: max(amount - level, 0.0) for asset, amount in shortfalls.items()}


def _buy_order(
    asset: str, notional: float, close: float, fee_rate: float, slippage: float
) -> PlannedOrder:
    price = close * (1 + slippage)
    return PlannedOrder("BUY", asset, notional / price, price, notional, notional * fee_rate, 0.0)


def _taxable_gain(
    holdings: Holdings,
    tax_config: TaxConfig | None,
    asset: str,
    quantity: float,
    proceeds: float,
) -> float:
    """Gain of selling ``quantity`` FIFO for ``proceeds``, after the exemption."""
    remaining = quantity
    cost = 0.0
    for lot in holdings.lots.get(asset, ()):
        if remaining <= 0:
            break
        used = min(lot.quantity, remaining)
        cost += used * lot.unit_cost
        remaining -= used
    exemption = tax_config.exemption(asset) if tax_config is not None else 0.0
    return (proceeds - cost) * (1.0 - exemption)


def _tax_aware_orders(
    rows: Sequence[AssetRow],
    prices: Mapping[str, float],
    equity: float,
    cash: float,
    rule: RebalanceRule,
    backtest_config: BacktestConfig,
    account: TaxAccount | None,
    holdings: Holdings,
    tax_config: TaxConfig | None,
    as_of: datetime,
) -> tuple[list[PlannedOrder], float, float, list[str]]:
    """Cash buys first; sell only what still deviates more than the hard band.

    Returns (orders, cash after, total tax, assets outside the hard band).
    """
    fee_rate = backtest_config.fee_rate
    slippage = backtest_config.slippage_rate
    hard_band = float(rule.hard_band)
    targets = {row.asset: row.target_weight for row in rows}
    values = {row.asset: row.value for row in rows}
    bought: dict[str, float] = {}

    def deviation(asset: str) -> float:
        return values[asset] / equity - targets[asset]

    def underweight(assets) -> dict[str, float]:
        return {a: -deviation(a) * equity for a in assets if deviation(a) < 0}

    def buy(shortfalls: Mapping[str, float]) -> None:
        nonlocal cash
        for asset, notional in _allocate(shortfalls, cash, fee_rate, rule.buys).items():
            if notional <= 0:
                continue
            cash -= notional * (1 + fee_rate)
            bought[asset] = bought.get(asset, 0.0) + notional
            values[asset] += notional / (1 + slippage)

    # 1. The cash and the deposit buy the underweight assets.
    buy(underweight(targets))

    over = [a for a in targets if deviation(a) > hard_band]
    under = [a for a in targets if deviation(a) < -hard_band]
    orders: list[PlannedOrder] = []
    total_tax = 0.0

    if over or under:

        def gain_per_euro(asset: str) -> float:
            """Taxable gain per euro of selling the asset's excess (FIFO)."""
            quantity = min(deviation(asset) * equity / prices[asset], holdings.quantity(asset))
            notional = quantity * prices[asset] * (1 - slippage)
            if notional <= 0:
                return 0.0
            proceeds = notional * (1 - fee_rate)
            return _taxable_gain(holdings, tax_config, asset, quantity, proceeds) / notional

        def sell(asset: str, value: float) -> None:
            nonlocal cash, total_tax
            quantity = min(value / prices[asset], holdings.quantity(asset))
            price = prices[asset] * (1 - slippage)
            notional = quantity * price
            if notional < rule.min_order:
                return
            fee = notional * fee_rate
            gain = _taxable_gain(holdings, tax_config, asset, quantity, notional - fee)
            tax = account.sell(asset, quantity, notional - fee, as_of) if account else 0.0
            cash += notional - fee - tax
            total_tax += tax
            values[asset] -= quantity * prices[asset]
            orders.append(PlannedOrder("SELL", asset, quantity, price, notional, fee, tax, gain))

        # 2. Assets above the hard band go back to their target.
        for asset in sorted(over, key=gain_per_euro):
            sell(asset, deviation(asset) * equity)

        # 3. Assets below it are funded by the overweight assets with the
        #    lowest taxable gain per euro (a loss first).
        rate = tax_config.rate if tax_config is not None else 0.0
        need = sum(-deviation(a) * equity for a in under) * (1 + fee_rate) - cash
        others = [a for a in targets if a not in over and deviation(a) > 0]
        for asset in sorted(others, key=gain_per_euro):
            if need <= 0:
                break
            # Net cash per euro of value sold, at the full tax rate, so the
            # estimate errs towards selling slightly more, never too little.
            net = (1 - slippage) * (1 - fee_rate - rate * max(gain_per_euro(asset), 0.0))
            if net <= 0:
                continue
            before = cash
            sell(asset, min(deviation(asset) * equity, need / net))
            need -= cash - before

        # 4. The proceeds buy the assets below the hard band first, then the rest.
        buy(underweight(under))
        buy(underweight(targets))

    for asset, notional in bought.items():
        if notional < rule.min_order:
            cash += notional * (1 + fee_rate)
            continue
        orders.append(_buy_order(asset, notional, prices[asset], fee_rate, slippage))
    return orders, cash, total_tax, over + under


def _allowance_used(
    holdings: Holdings, tax_config: TaxConfig | None, as_of: datetime
) -> float | None:
    """Allowance of the year of ``as_of`` used before the plan's sales."""
    if tax_config is None:
        return None
    if holdings.tax_year is not None and holdings.tax_year < as_of.year:
        return 0.0
    return min(holdings.allowance_used, tax_config.allowance)


def _allowance_left(tax_config: TaxConfig | None, used: float | None) -> float | None:
    if tax_config is None or used is None:
        return None
    return max(tax_config.allowance - used, 0.0)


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
    account.allowance_used = _allowance_used(holdings, tax_config, as_of)
    account.loss_pot = holdings.loss_pot
    new_year = holdings.tax_year is not None and holdings.tax_year < as_of.year
    account.taxed_income = 0.0 if new_year else holdings.taxed_income
    return account


def load_holdings_file(path: str | Path) -> Holdings:
    """Read holdings typed into a JSON file by hand.

    Format: ``{"cash": 0, "last_rebalance": "2025-12-15", "allowance_used":
    0, "loss_pot": 0, "taxed_income": 0, "tax_year": 2026, "lots": {"SPY":
    [{"quantity": 10, "unit_cost": 450.0, "bought": "2023-02-01"}]}}``; asset
    names are upper-cased. ``tax_year`` (optional) is the year the allowance
    and taxed income belong to; in a later year both count as 0.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read holdings file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("The holdings file must contain a JSON object.")
    try:
        return holdings_from_dict(data)
    except ValueError as exc:
        raise ValueError(f"Invalid holdings file {path}: {exc}") from exc


def holdings_from_dict(data: Mapping[str, object]) -> Holdings:
    """Holdings from the JSON object of a holdings file or a plan report."""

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
            tax_year=data.get("tax_year"),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(str(exc)) from exc
