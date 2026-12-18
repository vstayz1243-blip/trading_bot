"""Reconcile the dry-run journals with a recomputation of their plans.

Read-only: no network, no credentials, no broker. For every plan report
(``rebalance-<date>.json``) in a window the reconciliation

1. checks the evidence: the report's checksum, the dry-run journal of the
   same price date (same ``as_of``, ``dry_run`` true, no order submitted);
2. recomputes the plan with ``build_rebalance_plan`` from the report's own
   holdings, weights, rule, costs and tax settings, on prices up to the
   plan's price date only (no look-ahead). The prices come from the
   snapshot archive (``report_dir/snapshots/<date>/``, written by
   ``run_refresh``) when their checksum matches the report: then the
   recomputation is exact. Otherwise it falls back to the current snapshots
   in ``data_dir``, cut at the price date: an approximation, because
   adjusted prices change afterwards (dividends);
3. applies the risk limits recorded in the journal to the report's own plan
   again and compares the result with the journal's orders.

A difference above the tolerance (1 EUR or 0.5 %, whichever is larger)
fails the check, except in an approximate recomputation, where it is only
reported. Settings the report does not record (Vorabpauschale, base rates,
non-funds, and ``invest_cash`` in reports before it was recorded) come from
the portfolio file.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from backtesting.models import BacktestConfig
from backtesting.portfolio_file import PortfolioFile
from backtesting.rebalance import (
    AssetRow,
    PlannedOrder,
    RebalancePlan,
    RebalanceRule,
    build_rebalance_plan,
    holdings_from_dict,
)
from backtesting.reporting import BacktestReportError, load_rebalance_report
from backtesting.snapshots import load_json_snapshot, snapshot_checksum

REPORT_PREFIX = "rebalance-"
JOURNAL_PREFIX = "dry-run-"
# Copies of the snapshots each plan used (run_refresh), per price date,
# below report_dir.
SNAPSHOT_ARCHIVE = "snapshots"
TOLERANCE_EUR = 1.0
TOLERANCE_SHARE = 0.005


def within_tolerance(a: float, b: float) -> bool:
    return abs(a - b) <= max(TOLERANCE_EUR, TOLERANCE_SHARE * max(abs(a), abs(b)))


@dataclass(frozen=True, slots=True)
class Difference:
    """One compared value that differs by more than the tolerance."""

    check: str  # "plan" or "limits"
    item: str
    expected: float | str | None
    actual: float | str | None


@dataclass(frozen=True, slots=True)
class DayReconciliation:
    day: date
    report: str
    journal: str | None
    # "exact", "approximate" or None when the plan was not recomputed.
    recomputation: str | None
    problems: tuple[str, ...] = ()
    differences: tuple[Difference, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        if self.problems:
            return True
        return any(
            diff.check == "limits" or self.recomputation == "exact"
            for diff in self.differences
        )


@dataclass(frozen=True, slots=True)
class Reconciliation:
    start: date
    end: date
    days: tuple[DayReconciliation, ...] = field(default_factory=tuple)

    @property
    def failed(self) -> bool:
        return any(day.failed for day in self.days)


def reconcile_reports(
    portfolio: PortfolioFile,
    *,
    today: date,
    days: int = 30,
) -> Reconciliation:
    """Reconcile the plan reports of the last ``days`` days up to ``today``."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer.")
    start = today - timedelta(days=days - 1)
    report_dir = Path(portfolio.report_dir)
    results = []
    for path in sorted(report_dir.glob(f"{REPORT_PREFIX}*.json")):
        try:
            day = date.fromisoformat(path.stem[len(REPORT_PREFIX):])
        except ValueError:
            continue
        if start <= day <= today:
            results.append(reconcile_day(portfolio, path, day))
    return Reconciliation(start=start, end=today, days=tuple(results))


def reconcile_day(portfolio: PortfolioFile, report_path: Path, day: date) -> DayReconciliation:
    problems: list[str] = []
    notes: list[str] = []
    differences: list[Difference] = []
    try:
        report = load_rebalance_report(report_path)
    except (BacktestReportError, OSError, ValueError) as exc:
        return DayReconciliation(
            day, report_path.name, None, None,
            problems=(f"Plan nicht verifizierbar: {exc}",),
        )

    journal_path = report_path.parent / f"{JOURNAL_PREFIX}{day.isoformat()}.json"
    journal = _read_journal(journal_path, report, report_path, problems, notes)

    plan = _plan_from_report(report)
    recomputation = None
    try:
        recomputed, recomputation, replay_notes = _recompute(portfolio, report, day)
        notes.extend(replay_notes)
        differences.extend(_compare_plans(plan, recomputed))
    except _NoPrices as exc:
        notes.append(f"Plan nicht nachgerechnet: {exc}")

    if journal is not None:
        recorded = journal.get("risk_limits")
        if not isinstance(recorded, dict) or "type" not in recorded:
            # Journals before the portfolio limits (until 2026-12-14) record
            # no limit type; the limit code has changed since, so they are
            # not recomputed.
            notes.append("Journal ohne Art der Risiko-Limits (älteres Format); Limits nicht nachgerechnet.")
        else:
            differences.extend(_compare_limits(plan, journal, problems))

    return DayReconciliation(
        day=day,
        report=report_path.name,
        journal=journal_path.name if journal is not None else None,
        recomputation=recomputation,
        problems=tuple(problems),
        differences=tuple(differences),
        notes=tuple(notes),
    )


# ----------------------------------------------------------------------
# Evidence
# ----------------------------------------------------------------------

def _read_journal(path, report, report_path, problems, notes) -> dict[str, Any] | None:
    if not path.is_file():
        notes.append("Kein Dry-Run-Journal zu diesem Plan (z. B. manueller refresh).")
        return None
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(journal, dict):
            raise ValueError("kein JSON-Objekt")
    except (OSError, ValueError) as exc:
        problems.append(f"Journal nicht lesbar: {exc}")
        return None
    if journal.get("dry_run") is not True:
        problems.append("Journal ist nicht als Dry-Run markiert.")
    if journal.get("orders_submitted") is not False:
        problems.append("Journal meldet gesendete Orders.")
    if journal.get("as_of") != report.get("as_of"):
        problems.append(
            f"Kurstag von Journal ({journal.get('as_of')}) und Plan "
            f"({report.get('as_of')}) verschieden."
        )
    plan_report = journal.get("plan_report")
    if not isinstance(plan_report, str) or Path(plan_report).name != report_path.name:
        problems.append(f"Journal verweist auf einen anderen Plan: {plan_report}.")
    return journal


# ----------------------------------------------------------------------
# Recomputation of the plan
# ----------------------------------------------------------------------

class _NoPrices(Exception):
    pass


def _recompute(portfolio, report, day) -> tuple[RebalancePlan, str, list[str]]:
    notes: list[str] = []
    as_of = datetime.fromisoformat(report["as_of"])
    archive = Path(portfolio.report_dir) / SNAPSHOT_ARCHIVE / day.isoformat()
    bars = {}
    exact = True
    for asset, meta in report["snapshots"].items():
        name = f"{asset.lower()}-1d.json"
        snapshot = None
        archived = archive / name
        if archived.is_file():
            try:
                candidate = load_json_snapshot(archived)
                if snapshot_checksum(candidate) == meta["checksum_sha256"]:
                    snapshot = candidate
                else:
                    notes.append(f"Archiv von {asset} passt nicht zur Prüfsumme des Plans.")
            except (OSError, ValueError) as exc:
                notes.append(f"Archiv von {asset} nicht lesbar: {exc}")
        if snapshot is None:
            current = Path(portfolio.data_dir) / name
            if not current.is_file():
                raise _NoPrices(f"keine Kurse für {asset}")
            try:
                snapshot = load_json_snapshot(current)
            except (OSError, ValueError) as exc:
                raise _NoPrices(f"Kurse von {asset} nicht lesbar: {exc}") from exc
            if snapshot_checksum(snapshot) != meta["checksum_sha256"]:
                exact = False
        # Only prices up to the plan's price date: no look-ahead.
        bars[asset] = tuple(bar for bar in snapshot.bars if bar.timestamp <= as_of)

    tax_config = _tax_config(portfolio, report, notes)
    invest_cash = report.get("invest_cash")
    if invest_cash is None:
        invest_cash = portfolio.invest_cash
        notes.append("invest_cash nicht im Plan gespeichert; aus der Portfolio-Datei.")
    plan = build_rebalance_plan(
        bars,
        holdings_from_dict(report["holdings"]),
        report["weights"],
        RebalanceRule(**report["rule"]),
        BacktestConfig(**report["backtest_config"]),
        tax_config,
        now=datetime.fromisoformat(report["generated_at"]),
        contribution=float(report.get("contribution") or 0.0),
        invest_cash=bool(invest_cash),
    )
    if not exact:
        notes.append(
            "Näherung: Kurse von heute bis zum Kurstag, nicht die damaligen "
            "(kein passendes Archiv); bereinigte Kurse können sich seither "
            "geändert haben."
        )
    return plan, "exact" if exact else "approximate", notes


def _tax_config(portfolio, report, notes):
    recorded = report.get("tax_config")
    if recorded is None:
        return None
    base = portfolio.tax_config
    if base is None:
        notes.append("Steuer im Plan, aber nicht in der Portfolio-Datei; Standardwerte für den Rest.")
        from backtesting.taxes import TaxConfig

        base = TaxConfig()
    return replace(
        base,
        rate=recorded["rate"],
        allowance=recorded["allowance"],
        default_exemption=recorded["default_exemption"],
        exemptions=dict(recorded["exemptions"]),
    )


def _plan_from_report(report) -> RebalancePlan:
    """The plan exactly as the report recorded it."""
    holdings = report["holdings"]
    return RebalancePlan(
        as_of=datetime.fromisoformat(report["as_of"]),
        equity=float(report["equity"]),
        cash=float(holdings.get("cash", 0.0)),
        due=bool(report["due"]),
        reason=str(report["reason"]),
        rule=RebalanceRule(**report["rule"]),
        rows=tuple(AssetRow(**row) for row in report["rows"]),
        orders=tuple(PlannedOrder(**order) for order in report["orders"]),
        estimated_tax=float(report["estimated_tax"]),
        cash_after=float(report["cash_after"]),
        stale=bool(report["stale"]),
        contribution=float(report.get("contribution") or 0.0),
        allowance_used=report.get("allowance_used"),
        allowance_left=report.get("allowance_left"),
    )


def _compare_plans(recorded: RebalancePlan, recomputed: RebalancePlan) -> list[Difference]:
    diffs = []
    for name in ("equity", "estimated_tax", "cash_after"):
        a, b = getattr(recorded, name), getattr(recomputed, name)
        if not within_tolerance(a, b):
            diffs.append(Difference("plan", name, a, b))
    if recorded.due != recomputed.due:
        diffs.append(Difference("plan", "due", str(recorded.due), str(recomputed.due)))
    diffs.extend(_compare_orders("plan", _order_notionals(recorded.orders), _order_notionals(recomputed.orders)))
    return diffs


def _order_notionals(orders) -> dict[str, float]:
    result: dict[str, float] = {}
    for order in orders:
        key = f"{order.side} {order.asset}"
        result[key] = result.get(key, 0.0) + float(order.notional)
    return result


def _compare_orders(check, expected: dict[str, float], actual: dict[str, float]) -> list[Difference]:
    diffs = []
    for key in sorted(set(expected) | set(actual)):
        a, b = expected.get(key), actual.get(key)
        if a is None or b is None or not within_tolerance(a, b):
            diffs.append(Difference(check, key, a, b))
    return diffs


# ----------------------------------------------------------------------
# Risk limits
# ----------------------------------------------------------------------

def _compare_limits(plan, journal, problems) -> list[Difference]:
    # Imported here: the bot imports this package, not the other way round.
    from bot.rebalance_bot import apply_risk_limits
    from config.risk_limits import PortfolioRiskLimits, RiskLimits

    recorded = journal.get("risk_limits") or {}
    try:
        if recorded.get("type") == "portfolio":
            limits = PortfolioRiskLimits(
                max_order_pct=recorded["max_order_pct"],
                max_position_over_target=recorded["max_position_over_target"],
                max_order_value=recorded["max_order_value"],
                max_position_value=recorded["max_position_value"],
            )
        elif recorded.get("type") == "fixed":
            limits = RiskLimits(
                max_order_value=recorded["max_order_value"],
                max_position_value=recorded["max_position_value"],
            )
        else:
            problems.append(f"Unbekannte Art von Risiko-Limits im Journal: {recorded.get('type')}.")
            return []
        journal_orders = journal["orders"]
        actual = {}
        statuses = {}
        for order in journal_orders:
            key = f"{order['side']} {order['asset']}"
            if float(order.get("notional") or 0.0) > 0:
                actual[key] = actual.get(key, 0.0) + float(order["notional"])
            statuses[key] = str(order["status"])
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"Limits oder Orders im Journal unvollständig: {exc}")
        return []

    checked = apply_risk_limits(plan, limits)
    expected = {}
    expected_status = {}
    for order in checked:
        key = f"{order.side} {order.asset}"
        if order.notional > 0:
            expected[key] = expected.get(key, 0.0) + order.notional
        expected_status[key] = order.status
    diffs = _compare_orders("limits", expected, actual)
    for key in sorted(set(expected_status) & set(statuses)):
        if expected_status[key] != statuses[key]:
            diffs.append(Difference("limits", f"Status {key}", expected_status[key], statuses[key]))
    return diffs


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------

def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def render_markdown(result: Reconciliation) -> str:
    lines = [
        "# Abgleich: Dry-Run-Journale gegen nachgerechnete Pläne",
        "",
        f"Zeitraum: {result.start.isoformat()} bis {result.end.isoformat()} "
        f"({len(result.days)} Plan/Pläne)",
        "",
    ]
    if not result.days:
        lines += ["Keine Rebalancing-Berichte im Zeitraum.", ""]
    else:
        lines += [
            "| Datum | Journal | Nachrechnung | Abweichungen | Ergebnis |",
            "|---|---|---|---:|---|",
        ]
        labels = {"exact": "exakt", "approximate": "Näherung", None: "keine"}
        for day in result.days:
            lines.append(
                f"| {day.day.isoformat()} | {'ja' if day.journal else 'nein'} | "
                f"{labels[day.recomputation]} | {len(day.differences)} | "
                f"{'FEHLER' if day.failed else 'ok'} |"
            )
        lines.append("")
        for day in result.days:
            if not (day.problems or day.differences or day.notes):
                continue
            lines += [f"## {day.day.isoformat()}", ""]
            lines += [f"- Problem: {problem}" for problem in day.problems]
            for diff in day.differences:
                kind = "Plan" if diff.check == "plan" else "Limits"
                lines.append(
                    f"- {kind}: {diff.item}: erwartet {_fmt(diff.expected)}, "
                    f"gefunden {_fmt(diff.actual)}"
                )
            lines += [f"- Hinweis: {note}" for note in day.notes]
            lines.append("")
    lines += [
        f"Toleranz: {TOLERANCE_EUR:g} € oder {TOLERANCE_SHARE * 100:g} %. Abweichungen "
        "einer Näherung zählen nicht als Fehler.",
        "",
        "Ergebnis: " + ("FEHLER gefunden." if result.failed else "keine Fehler."),
        "",
        "Nur Auswertung: kein Netz, keine Zugangsdaten, keine Order.",
    ]
    return "\n".join(lines) + "\n"
