"""Daily rebalancing bot: the rule the backtests support, dry run only.

Once per weekday after the close the bot loads fresh snapshots for the
assets of a portfolio file, builds the rebalancing plan (yearly, with a
band, no automatic stop) for the holdings file and records what it would
do in a dry-run journal. It replaces the LLM agents as the default mode of
``main.py``; the old mode stays available with ``--mode llm``.

Safety:

- Orders are never sent. The bot refuses to run unless ``SETTINGS.dry_run``
  is True, and it imports neither the broker client nor the order
  executor.
- Every planned order passes the portfolio limits
  ``PORTFOLIO_RISK_LIMITS``: no order above a share of the depot value
  (capped in EUR) and no buy that lifts a position above its target weight
  plus a margin (capped in EUR). With stale prices or an unusable depot
  value every order is ``BLOCKED`` (fail closed). The single-stock
  ``RISK_LIMITS`` can still be passed and work as before. Orders the limits
  cut are marked ``LIMITED`` or ``BLOCKED`` in the journal, together with
  the limits that applied.
- A run that fails on a network outage is retried after a delay
  (``bot/run_guard.py``); other errors, above all the dry-run check, fail at
  once. The outcome goes to ``<report_dir>/run-status-<date>.json``; a final
  failure also shows a local macOS notification.
- Before each guarded run the earlier run-status files are checked
  (``backtesting/run_health.py``); missed weekdays are logged as a warning
  and, if the previous expected runs did not succeed, notified once. The
  check never blocks or fails the run.
- Deposits (savings plan) are only assumed: a ``"deposit"`` in the
  portfolio file is planned once per month (or once), a one-off
  ``deposit`` passed to the bot on its run. They add to the plan's cash and
  buy the underweight assets; no money moves and the holdings stay
  read-only. The journal marks the deposit as assumed.
- Holdings come from the hand-kept JSON file, or with an injected
  ``holdings_loader`` from Trading 212 through a read-only wrapper
  (``bot/t212_holdings.py``); this module itself reads no credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from backtesting.cli import run_refresh
from backtesting.portfolio_file import PortfolioFile, load_portfolio_file
from backtesting.rebalance import Holdings, RebalancePlan, load_holdings_file
from backtesting.run_health import check_run_health
from config.risk_limits import (
    PORTFOLIO_RISK_LIMITS,
    PortfolioRiskLimits,
    RiskLimits,
)
from bot.run_guard import (
    DEFAULT_RETRIES,
    DEFAULT_RETRY_DELAY_MINUTES,
    NOTIFICATION_TITLE,
    MacNotifier,
    Notifier,
    attempt_record,
    is_transient,
    safe_notify,
    write_run_status,
)
from config.settings import SETTINGS

logger = logging.getLogger(__name__)

DEFAULT_RUN_AT = time(22, 30)
# Before this time (Frankfurt) today's daily bar may still be unfinished.
MARKET_TIMEZONE = ZoneInfo("Europe/Berlin")
PRICES_FINAL_AT = time(18, 0)
JOURNAL_PREFIX = "dry-run-"
# Every scheduled deposit a run assumed, by run date. Unlike the journals
# (named after the date of the prices, so a day without new prices
# overwrites the previous one) entries here are never overwritten by a
# later day.
DEPOSIT_LEDGER = "deposit-ledger.json"
DEPOSIT_NOTE = (
    "Einzahlung nur angenommen: Im Dry-Run wird kein Geld bewegt und der "
    "Bestand nicht verändert."
)


@dataclass(frozen=True, slots=True)
class CheckedOrder:
    side: str
    asset: str
    planned_quantity: float
    planned_notional: float
    quantity: float
    notional: float
    price: float
    status: str  # OK, LIMITED or BLOCKED
    reason: str
    order_cap: float | None = None
    position_cap: float | None = None
    # Planned tax and taxable gain of a sale, scaled to the checked quantity
    # (an estimate: the allowance makes the tax not strictly proportional).
    estimated_tax: float = 0.0
    realised_gain: float = 0.0
    # Planned fee, scaled to the checked quantity.
    fee: float = 0.0


Limits = RiskLimits | PortfolioRiskLimits


@dataclass(frozen=True, slots=True)
class EffectiveLimits:
    """The caps that apply to one plan, in EUR."""

    order_cap: float
    position_caps: dict[str, float]
    blocked: str | None = None  # reason to block every order (fail closed)

    def position_cap(self, asset: str) -> float:
        return self.position_caps.get(asset, 0.0)


def effective_limits(plan: RebalancePlan, limits: Limits) -> EffectiveLimits:
    """Resolve ``limits`` to EUR caps for ``plan``.

    Fixed ``RiskLimits`` apply as they are. ``PortfolioRiskLimits`` depend on
    the depot value of the plan; with stale prices or an unusable depot value
    they block every order instead of guessing.
    """
    if isinstance(limits, RiskLimits):
        return EffectiveLimits(
            limits.max_order_value,
            {row.asset: limits.max_position_value for row in plan.rows},
        )
    if not isinstance(limits, PortfolioRiskLimits):
        raise TypeError("limits must be RiskLimits or PortfolioRiskLimits.")
    blocked = None
    if plan.stale:
        blocked = "stale prices"
    elif limits.order_cap(plan.equity) <= 0:
        blocked = "depot value unknown"
    if blocked:
        return EffectiveLimits(0.0, {row.asset: 0.0 for row in plan.rows}, blocked)
    return EffectiveLimits(
        limits.order_cap(plan.equity),
        {row.asset: limits.position_cap(plan.equity, row.target_weight) for row in plan.rows},
    )


def limits_journal(plan: RebalancePlan, limits: Limits) -> dict[str, Any]:
    """Configuration and resolved caps of ``limits`` for the journal."""
    effective = effective_limits(plan, limits)
    if isinstance(limits, RiskLimits):
        config = {
            "type": "fixed",
            "max_order_value": limits.max_order_value,
            "max_position_value": limits.max_position_value,
        }
    else:
        config = {
            "type": "portfolio",
            "max_order_pct": limits.max_order_pct,
            "max_position_over_target": limits.max_position_over_target,
            "max_order_value": limits.max_order_value,
            "max_position_value": limits.max_position_value,
        }
    return {
        **config,
        "equity": plan.equity,
        "order_cap": effective.order_cap,
        "position_caps": dict(effective.position_caps),
        "blocked": effective.blocked,
    }


def apply_risk_limits(
    plan: RebalancePlan, limits: Limits = PORTFOLIO_RISK_LIMITS
) -> tuple[CheckedOrder, ...]:
    """Cut each planned order to the risk limits.

    Sales come first. When a sale is cut, it frees less cash than the plan
    assumed, so the buys are then scaled down to the cash that the cut
    sales (plus the cash and deposit of the plan) actually provide. An order
    the limits cut below the rule's ``min_order`` is blocked, like the plan
    skips such orders.

    Cash the plan meant to spend but the limits left over goes to the
    underweight assets without a planned order, largest shortfall first, up
    to their target value and within the same caps (an ``"added"`` order
    after the planned ones, ``planned_quantity`` 0). Without a planned buy
    nothing is added: cash the plan keeps stays.
    """
    values = {row.asset: row.value for row in plan.rows}
    effective = effective_limits(plan, limits)
    order_cap = effective.order_cap
    step = 10 ** -limits.quantity_precision

    def floor_quantity(notional: float, price: float) -> float:
        if price <= 0 or notional <= 0:
            return 0.0
        quantity = math.floor(notional / price / step + 1e-9) * step
        return round(quantity, limits.quantity_precision)

    min_order = plan.rule.min_order

    def checked_order(order, quantity, reasons, position_cap=None) -> CheckedOrder:
        if effective.blocked:
            quantity, reasons = 0.0, [f"blocked: {effective.blocked}"]
        quantity = min(quantity, floor_quantity(order.notional, order.price) or quantity)
        if reasons and 0 < quantity * order.price < min_order:
            # The plan skips orders below min_order; an order the limits cut
            # below it is skipped the same way (its cash stays).
            quantity = 0.0
            reasons = reasons + [f"below min_order {min_order:g} after limits"]
        share = quantity / order.quantity if order.quantity > 0 else 0.0
        if quantity <= 0:
            status = "BLOCKED"
        elif reasons:
            status = "LIMITED"
        else:
            status = "OK"
        return CheckedOrder(
            side=order.side,
            asset=order.asset,
            planned_quantity=order.quantity,
            planned_notional=order.notional,
            quantity=quantity,
            notional=quantity * order.price,
            price=order.price,
            status=status,
            reason=", ".join(reasons) or "within limits",
            order_cap=order_cap,
            position_cap=position_cap,
            estimated_tax=getattr(order, "estimated_tax", 0.0) * share,
            realised_gain=getattr(order, "realised_gain", 0.0) * share,
            fee=getattr(order, "fee", 0.0) * share,
        )

    results: dict[int, CheckedOrder] = {}
    cash = plan.cash + plan.contribution
    for index, order in enumerate(plan.orders):
        if order.side != "SELL":
            continue
        reasons = []
        notional = min(order.notional, order_cap)
        if notional < order.notional:
            reasons.append(f"max_order_value {order_cap:g}")
        checked = checked_order(order, floor_quantity(notional, order.price), reasons)
        results[index] = checked
        share = checked.notional / order.notional if order.notional > 0 else 0.0
        cash += (order.notional - order.fee - order.estimated_tax) * share

    buys = []
    for index, order in enumerate(plan.orders):
        if order.side != "BUY":
            continue
        reasons = []
        notional = min(order.notional, order_cap)
        if notional < order.notional:
            reasons.append(f"max_order_value {order_cap:g}")
        position_cap = effective.position_cap(order.asset)
        room = max(position_cap - values.get(order.asset, 0.0), 0.0)
        if notional > room:
            notional = room
            reasons.append(f"max_position_value {position_cap:g}")
        buys.append((index, order, notional, reasons, position_cap))

    fee_rate = {
        index: (order.fee / order.notional if order.notional > 0 else 0.0)
        for index, order, _, _, _ in buys
    }
    needed = sum(notional * (1 + fee_rate[index]) for index, _, notional, _, _ in buys)
    budget = max(cash, 0.0)
    scale = min(1.0, budget / needed) if needed > 0 else 1.0
    for index, order, notional, reasons, position_cap in buys:
        if scale < 1.0 - 1e-12:
            notional *= scale
            reasons = reasons + ["cash after limited sales"]
        results[index] = checked_order(
            order, floor_quantity(notional, order.price), reasons, position_cap
        )

    checked = tuple(results[index] for index in range(len(plan.orders)))
    if effective.blocked or not buys:
        return checked

    # Cash the planned buys were meant to use but the limits left over.
    intended = sum(order.notional + order.fee for _, order, _, _, _ in buys)
    spent = sum(results[index].notional + results[index].fee for index, *_ in buys)
    leftover = min(intended, budget) - spent
    rows = {row.asset: row for row in plan.rows}
    reference = next(
        (order for _, order, _, _, _ in buys
         if order.notional > 0 and rows.get(order.asset) and rows[order.asset].price > 0),
        None,
    )
    if leftover < min_order or reference is None:
        return checked

    # Same costs as the planned buys: price markup (slippage) and fee rate.
    markup = reference.price / rows[reference.asset].price
    fee_rate_added = reference.fee / reference.notional
    planned_assets = {order.asset for order in plan.orders}
    shortfalls = sorted(
        (
            (row.target_weight * plan.equity - row.value, row)
            for row in plan.rows
            if row.asset not in planned_assets and row.price > 0
        ),
        key=lambda item: -item[0],
    )
    added = []
    for shortfall, row in shortfalls:
        if shortfall <= 0 or leftover < min_order:
            break
        price = row.price * markup
        position_cap = effective.position_cap(row.asset)
        notional = min(
            shortfall,
            leftover / (1 + fee_rate_added),
            order_cap,
            max(position_cap - row.value, 0.0),
        )
        quantity = floor_quantity(notional, price)
        notional = quantity * price
        if quantity <= 0 or notional < min_order:
            continue
        fee = notional * fee_rate_added
        leftover -= notional + fee
        added.append(
            CheckedOrder(
                side="BUY",
                asset=row.asset,
                planned_quantity=0.0,
                planned_notional=0.0,
                quantity=quantity,
                notional=notional,
                price=price,
                status="OK",
                reason="added: cash left after limits",
                order_cap=order_cap,
                position_cap=position_cap,
                fee=fee,
            )
        )
    return checked + tuple(added)


def cash_after_limits(plan: RebalancePlan, checked: tuple[CheckedOrder, ...]) -> float:
    """Cash left after the orders as checked against the limits (in EUR).

    Unlike ``plan.cash_after`` this counts only what the checked orders
    would move: cash and deposit, plus sales after fee and tax, minus buys
    with fee.
    """
    cash = plan.cash + plan.contribution
    for order in checked:
        if order.side == "SELL":
            cash += order.notional - order.fee - order.estimated_tax
        else:
            cash -= order.notional + order.fee
    return cash


def _eur(value: float) -> str:
    """``12345.6`` as ``12.346`` (German thousands separator, whole euros)."""
    return f"{value:,.0f}".replace(",", ".")


def position_cap_warning(plan: RebalancePlan, limits: Limits) -> dict[str, Any] | None:
    """Early warning that the fixed position cap starts to shape the portfolio.

    The portfolio limits cap each position at ``max_position_value`` EUR.
    Once that is below an asset's target plus the rebalancing band (of the
    depot value), the cap can stop the asset before it even leaves its band;
    a little later it lies below the target itself and the asset can never
    reach it. Returns the details and a German message, or None while the
    cap is above target + band for every asset (or for fixed limits and an
    unusable depot value). Changes no limit.
    """
    if not isinstance(limits, PortfolioRiskLimits):
        return None
    equity = plan.equity
    if isinstance(equity, bool) or not math.isfinite(equity) or equity <= 0 or not plan.rows:
        return None
    cap = limits.max_position_value
    band = plan.rule.band
    assets = [
        row.asset for row in plan.rows if cap < (row.target_weight + band) * equity
    ]
    if not assets:
        return None
    largest = max(row.target_weight for row in plan.rows)
    below_target_from = cap / largest if largest > 0 else None
    message = (
        f"Fester Positions-Cap {_eur(cap)} € liegt unter Ziel + Band "
        f"({band * 100:g} Punkte) für {len(assets)} Titel bei {_eur(equity)} € "
        "Depotwert."
    )
    if below_target_from is not None:
        message += (
            f" Ab {_eur(below_target_from)} € Depotwert erreichen sie ihr Ziel "
            "nicht mehr."
        )
    message += " Cap überprüfen (Freigabe nötig, docs/proposals/risk-limits-2026-12-14.md)."
    return {
        "position_cap": cap,
        "equity": equity,
        "band": band,
        "assets": assets,
        "below_target_from": below_target_from,
        "message": message,
    }


def prices_provisional(as_of: datetime, now: datetime) -> bool:
    """Whether the plan's prices may still be today's unfinished bar.

    True if the last price date is today (in Frankfurt) and it is before
    ``PRICES_FINAL_AT`` there (Xetra closes 17:30, data arrive delayed). A
    naive ``now`` counts as local time.
    """
    local = now.astimezone(MARKET_TIMEZONE)
    return as_of.date() >= local.date() and local.time() < PRICES_FINAL_AT


def scheduled_deposit(portfolio: PortfolioFile, today: date) -> float:
    """The portfolio's deposit to assume on ``today``, or 0.

    A monthly deposit is assumed on the first run on or after its day of
    the month, a single one on the first run on or after its date. The
    deposit ledger (and, for runs before it existed, the dry-run journals)
    in ``report_dir`` tell whether an earlier day already assumed it; a run
    again on the same day assumes it again. An unreadable ledger assumes no
    deposit, so the plan never spends money that may not be there.
    """
    deposit = portfolio.deposit
    if deposit is None:
        return 0.0
    if deposit.every == "monthly":
        if today.day < deposit.day:
            return 0.0
        start = today.replace(day=deposit.day)
        on = None
    else:
        if today < deposit.on:
            return 0.0
        start = deposit.on
        on = deposit.on.isoformat()
    try:
        ledger = _read_deposit_ledger(portfolio.report_dir)
    except ValueError:
        logger.warning(
            "Einzahlungs-Protokoll %s nicht lesbar; keine Einzahlung angenommen.",
            portfolio.report_dir / DEPOSIT_LEDGER,
        )
        return 0.0
    for entry in ledger:
        if (
            start <= date.fromisoformat(entry["date"]) < today
            and entry.get("every") == deposit.every
            and entry.get("on") == on
        ):
            return 0.0
    for path in sorted(portfolio.report_dir.glob(f"{JOURNAL_PREFIX}*.json")):
        try:
            journal = json.loads(path.read_text(encoding="utf-8"))
            ran = datetime.fromisoformat(journal["generated_at"]).date()
            earlier = journal.get("deposit") or {}
            scheduled = float(earlier.get("scheduled") or 0.0)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            logger.warning("Dry-Run-Journal %s nicht lesbar; für die Einzahlung ignoriert.", path)
            continue
        if (
            start <= ran < today
            and scheduled > 0
            and earlier.get("every") == deposit.every
            and earlier.get("on") == on
        ):
            return 0.0
    return float(deposit.amount)


def deposit_arrived(report_dir: Path, today: date, cash: float, amount: float) -> bool:
    """Whether the holdings' ``cash`` already contains a deposit of ``amount``.

    Compares ``cash`` with the cash of the latest dry-run journal written
    on an earlier day. In the dry run no order moves money, so a rise of at
    least ``amount`` means the real deposit has arrived; assuming it as well
    would count it twice. Without such a journal nothing is detected. Other
    inflows (a manual sale) can also trigger it; the plan then assumes
    no deposit, which never spends money that is not there.
    """
    latest: tuple[float, float] | None = None
    for path in Path(report_dir).glob(f"{JOURNAL_PREFIX}*.json"):
        try:
            journal = json.loads(path.read_text(encoding="utf-8"))
            ran_at = datetime.fromisoformat(journal["generated_at"])
            previous = float(journal["cash"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        if ran_at.date() >= today or not math.isfinite(previous):
            continue
        stamp = ran_at.timestamp()
        if latest is None or stamp > latest[0]:
            latest = (stamp, previous)
    if latest is None:
        return False
    return cash - latest[1] >= amount - 0.005


def _read_deposit_ledger(report_dir: Path) -> list[dict[str, Any]]:
    """Entries of the deposit ledger; [] if there is none.

    Raises ``ValueError`` if the file exists but is not a valid ledger.
    """
    path = Path(report_dir) / DEPOSIT_LEDGER
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["entries"]
        if not isinstance(entries, list):
            raise TypeError("entries must be a list")
        for entry in entries:
            date.fromisoformat(entry["date"])
            float(entry["amount"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Invalid deposit ledger {path}.") from exc
    return entries


def record_deposit(
    report_dir: Path,
    day: date,
    every: str,
    on: str | None,
    amount: float,
    arrived: bool = False,
) -> Path:
    """Note in the ledger that the run of ``day`` assumed this deposit.

    ``arrived`` marks a deposit that was not assumed because it already
    showed up as cash; it still counts as this period's deposit. A second
    run on the same day replaces that day's entry. The file is written
    atomically.
    """
    path = Path(report_dir) / DEPOSIT_LEDGER
    try:
        entries = _read_deposit_ledger(report_dir)
    except ValueError:
        # Keep the broken file for inspection; start a fresh ledger.
        broken = path.with_name(f"{path.name}.broken")
        path.replace(broken)
        logger.warning("Einzahlungs-Protokoll ungültig, gesichert als %s.", broken)
        entries = []
    entries = [
        entry
        for entry in entries
        if not (
            entry["date"] == day.isoformat()
            and entry.get("every") == every
            and entry.get("on") == on
        )
    ]
    entry = {"date": day.isoformat(), "every": every, "on": on, "amount": float(amount)}
    if arrived:
        entry["arrived"] = True
    entries.append(entry)
    entries.sort(key=lambda entry: entry["date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(
        json.dumps({"entries": entries}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def next_run(now: datetime, run_at: time = DEFAULT_RUN_AT) -> datetime:
    """The next weekday at ``run_at`` strictly after ``now``."""
    candidate = datetime.combine(now.date(), run_at, tzinfo=now.tzinfo)
    if candidate <= now:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


class RebalanceBot:
    def __init__(
        self,
        portfolio_path: str | Path,
        run_at: time = DEFAULT_RUN_AT,
        *,
        refresh: Callable[..., tuple[Path, RebalancePlan]] = run_refresh,
        holdings_loader: Callable[[], Any] | None = None,
        limits: Limits = PORTFOLIO_RISK_LIMITS,
        settings: Any = SETTINGS,
        clock: Callable[[], datetime] = datetime.now,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        retries: int = DEFAULT_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY_MINUTES * 60,
        notifier: Notifier | None = None,
        notify_on_success: bool = False,
        deposit: float = 0.0,
    ) -> None:
        if not isinstance(run_at, time):
            raise TypeError("run_at must be a datetime.time.")
        if not isinstance(limits, (RiskLimits, PortfolioRiskLimits)):
            raise TypeError("limits must be RiskLimits or PortfolioRiskLimits.")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a non-negative integer.")
        if (
            isinstance(retry_delay, bool)
            or not isinstance(retry_delay, (int, float))
            or not math.isfinite(retry_delay)
            or retry_delay < 0
        ):
            raise ValueError("retry_delay must be a non-negative number of seconds.")
        if (
            isinstance(deposit, bool)
            or not isinstance(deposit, (int, float))
            or not math.isfinite(deposit)
            or deposit < 0
        ):
            raise ValueError("deposit must be a non-negative number of EUR.")
        # One-off deposit assumed on every run of this bot (main.py allows
        # it only with --once).
        self.deposit = float(deposit)
        self.portfolio_path = Path(portfolio_path)
        self.run_at = run_at
        self.refresh = refresh
        self.holdings_loader = holdings_loader
        self.limits = limits
        self.settings = settings
        self.clock = clock
        self.sleep = sleep
        self.retries = retries
        self.retry_delay = float(retry_delay)
        self.notifier = MacNotifier() if notifier is None else notifier
        self.notify_on_success = notify_on_success

    def _check_dry_run(self) -> None:
        if getattr(self.settings, "dry_run", None) is not True:
            raise RuntimeError(
                "Sicherheitsabbruch: der Rebalancing-Bot läuft nur im Dry-Run."
            )

    def run_once(self) -> Path:
        """Refresh data, plan, check limits and write the dry-run journal."""
        self._check_dry_run()
        portfolio = load_portfolio_file(self.portfolio_path)
        run_day = self.clock().date()
        scheduled = scheduled_deposit(portfolio, run_day)
        options: dict[str, Any] = {}
        if self.holdings_loader is not None:
            options["holdings_loader"] = self.holdings_loader
        arrived = 0.0
        if scheduled > 0:
            holdings = self._load_holdings(portfolio)
            if holdings is not None:
                # Plan with exactly the holdings that were checked.
                options["holdings_loader"] = lambda: holdings
                if deposit_arrived(portfolio.report_dir, run_day, holdings.cash, scheduled):
                    logger.info(
                        "Einzahlung von %.2f EUR ist bereits als Cash im Bestand; "
                        "sie wird nicht zusätzlich angenommen.",
                        scheduled,
                    )
                    arrived, scheduled = scheduled, 0.0
        contribution = scheduled + self.deposit
        if contribution > 0:
            # Only planned: the deposit is added to the plan's cash, nothing moves.
            options["contribution"] = contribution
            logger.info("Einzahlung angenommen (nur geplant): %.2f EUR", contribution)
        plan_path, plan = self.refresh(portfolio, **options)
        checked = apply_risk_limits(plan, self.limits)
        self._check_dry_run()

        logger.info("Rebalancing-Plan %s: %s", plan.as_of.date(), plan.reason)
        if plan.stale:
            logger.warning("Die Kursdaten sind veraltet; der Plan ist unsicher.")
        provisional = prices_provisional(plan.as_of, self.clock())
        if provisional:
            logger.warning(
                "Kurse vom %s sind vorläufig: Lauf vor %s Uhr (Frankfurt), der "
                "Tageskurs kann sich noch ändern. Der reguläre Lauf ist um %s.",
                plan.as_of.date(),
                PRICES_FINAL_AT.strftime("%H:%M"),
                DEFAULT_RUN_AT.strftime("%H:%M"),
            )
        cash_checked = cash_after_limits(plan, checked)
        cap_warning = position_cap_warning(plan, self.limits)
        if cap_warning is not None:
            logger.warning(cap_warning["message"])
        for order in checked:
            logger.info(
                "DRY-RUN (nicht gesendet): %s %s %.6f ~ %.2f | %s (%s)",
                order.side,
                order.asset,
                order.quantity,
                order.notional,
                order.status,
                order.reason,
            )

        journal = {
            "dry_run": True,
            "orders_submitted": False,
            "generated_at": self.clock().isoformat(),
            "portfolio": portfolio.name,
            "plan_report": str(plan_path),
            "as_of": plan.as_of.isoformat(),
            "stale": plan.stale,
            "provisional_prices": provisional,
            "due": plan.due,
            "reason": plan.reason,
            "deposit": {
                "amount": plan.contribution,
                "scheduled": scheduled,
                "one_off": self.deposit,
                "every": portfolio.deposit.every if scheduled or arrived else None,
                "on": (
                    portfolio.deposit.on.isoformat()
                    if (scheduled or arrived) and portfolio.deposit.on
                    else None
                ),
                "arrived": arrived,
                "assumed": plan.contribution > 0,
                "note": DEPOSIT_NOTE if plan.contribution > 0 else None,
            },
            "cash": plan.cash,
            # Cash after the planned orders and after the orders as checked.
            "cash_after": round(plan.cash_after, 2),
            "cash_after_checked": round(cash_checked, 2),
            "estimated_tax": plan.estimated_tax,
            # Tax of the orders as checked against the limits (estimate).
            "estimated_tax_checked": sum(order.estimated_tax for order in checked),
            "tax": {
                "tax_aware": plan.rule.hard_band is not None,
                "hard_band": plan.rule.hard_band,
                "allowance_used": plan.allowance_used,
                "allowance_left": plan.allowance_left,
            },
            "risk_limits": limits_journal(plan, self.limits),
            "position_cap_warning": cap_warning,
            "orders": [
                {
                    "side": order.side,
                    "asset": order.asset,
                    "planned_quantity": order.planned_quantity,
                    "planned_notional": order.planned_notional,
                    "quantity": order.quantity,
                    "notional": order.notional,
                    "price": order.price,
                    "status": order.status,
                    "reason": order.reason,
                    "order_cap": order.order_cap,
                    "position_cap": order.position_cap,
                    "estimated_tax": order.estimated_tax,
                    "realised_gain": order.realised_gain,
                    "fee": order.fee,
                }
                for order in checked
            ],
        }
        path = portfolio.report_dir / f"{JOURNAL_PREFIX}{plan.as_of.date().isoformat()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(journal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("Dry-Run-Journal: %s", path)
        if scheduled > 0 or arrived > 0:
            record_deposit(
                portfolio.report_dir,
                run_day,
                portfolio.deposit.every,
                portfolio.deposit.on.isoformat() if portfolio.deposit.on else None,
                scheduled or arrived,
                arrived=arrived > 0,
            )
        return path

    def _load_holdings(self, portfolio: PortfolioFile) -> Holdings | None:
        """The holdings the plan will use, or None if they cannot be read.

        Only used to see whether a deposit already arrived; on an error the
        run goes on as before and the refresh reads (and reports) them.
        """
        try:
            if self.holdings_loader is not None:
                return self.holdings_loader()
            return load_holdings_file(portfolio.holdings_file)
        except Exception as exc:  # noqa: BLE001 - the refresh reports it
            logger.warning(
                "Bestand vorab nicht lesbar (%s); Einzahlung ohne Abgleich angenommen.",
                type(exc).__name__,
            )
            return None

    async def run_guarded(self) -> Path:
        """Run once; retry network failures, record and report the outcome.

        Returns the journal path. After the last failed attempt the error is
        raised again, once the status file is written and the notification
        is sent.
        """
        day = self.clock()
        self._warn_missed_runs(day)
        attempts: list[dict[str, Any]] = []
        for number in range(1, self.retries + 2):
            started = self.clock()
            try:
                # run_once checks DRY_RUN itself, so every attempt does.
                path = await asyncio.to_thread(self.run_once)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempts.append(attempt_record(number, started, self.clock(), exc))
                if is_transient(exc) and number <= self.retries:
                    logger.warning(
                        "Lauf %d fehlgeschlagen (Netzwerk: %s). Neuer Versuch in %.0f Minuten.",
                        number,
                        type(exc).__name__,
                        self.retry_delay / 60,
                    )
                    await self.sleep(self.retry_delay)
                    continue
                self._finish(day, attempts, None, exc)
                raise
            attempts.append(attempt_record(number, started, self.clock(), None))
            self._finish(day, attempts, path, None)
            return path
        raise AssertionError("unreachable")  # pragma: no cover

    def _warn_missed_runs(self, now: datetime) -> None:
        """Warn about earlier missed runs; never raises, never blocks."""
        try:
            report_dir = load_portfolio_file(self.portfolio_path).report_dir
            health = check_run_health(report_dir, now, run_at=self.run_at, exclude_today=True)
            if health.missed:
                logger.warning(
                    "Verpasste Rebalancing-Läufe (Werktage ohne erfolgreichen Lauf): %s",
                    ", ".join(day.isoformat() for day in health.missed),
                )
            # Notify once per run, and only for a gap right before it (the
            # previous expected runs did not succeed). A first run without
            # any status file is no gap.
            if health.has_status_files and health.missed_since_success:
                last = health.last_success.isoformat() if health.last_success else "nie"
                safe_notify(
                    self.notifier,
                    NOTIFICATION_TITLE,
                    f"Verpasste Dry-Run-Läufe: {len(health.missed_since_success)}, "
                    f"letzter erfolgreicher Lauf: {last}.",
                )
        except Exception:  # noqa: BLE001 - the check must never stop the run
            logger.warning("Prüfung auf verpasste Läufe fehlgeschlagen.", exc_info=True)

    def _finish(
        self,
        day: datetime,
        attempts: list[dict[str, Any]],
        journal: Path | None,
        error: BaseException | None,
    ) -> None:
        status_path = None
        try:
            report_dir = load_portfolio_file(self.portfolio_path).report_dir
            status_path = write_run_status(report_dir, day, attempts, journal)
            logger.info("Lauf-Status: %s", status_path)
        except Exception:  # noqa: BLE001 - must not mask the run's own outcome
            logger.warning("Lauf-Status konnte nicht geschrieben werden.", exc_info=True)
        if error is not None:
            logger.error(
                "Rebalancing-Lauf nach %d Versuch(en) fehlgeschlagen: %s: %s",
                len(attempts),
                type(error).__name__,
                error,
            )
            safe_notify(
                self.notifier,
                NOTIFICATION_TITLE,
                f"Dry-Run-Lauf fehlgeschlagen nach {len(attempts)} Versuch(en): "
                f"{type(error).__name__}: {error}",
            )
        elif self.notify_on_success:
            safe_notify(
                self.notifier,
                NOTIFICATION_TITLE,
                f"Dry-Run-Lauf erfolgreich ({len(attempts)} Versuch(e)).",
            )

    async def run(self) -> None:
        """Run once per weekday at ``run_at`` until cancelled."""
        self._check_dry_run()
        logger.info(
            "Rebalancing-Bot gestartet | Portfolio=%s | täglich %s | DRY_RUN=%s",
            self.portfolio_path,
            self.run_at.strftime("%H:%M"),
            self.settings.dry_run,
        )
        while True:
            now = self.clock()
            due = next_run(now, self.run_at)
            logger.info("Nächster Lauf: %s", due.isoformat(timespec="minutes"))
            await self.sleep(max((due - now).total_seconds(), 0.0))
            try:
                await self.run_guarded()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Rebalancing-Lauf fehlgeschlagen.")

