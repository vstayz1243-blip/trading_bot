"""Weekly summary of the rebalancing reports: read-only.

``summarize_reports`` reads the verified ``rebalance-<date>.json`` plans the
daily refresh writes into a report directory and, where one exists, the
matching ``dry-run-<date>.json`` journal of the rebalancing bot.
``render_markdown`` turns the result into a short German Markdown page.
Where the bot wrote ``run-status-<date>.json`` files, the page also lists
their outcomes and the weekdays without a succeeded run
(``backtesting/run_health.py``).

Nothing here contacts a broker, reads credentials or submits an order; plan
reports that fail verification are skipped and counted, never trusted.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from backtesting.reporting import BacktestReportError, load_rebalance_report
from backtesting.run_health import RunStatusEntry, check_run_health

PLAN_PREFIX = "rebalance-"
JOURNAL_PREFIX = "dry-run-"
ORDER_STATUSES = ("OK", "LIMITED", "BLOCKED")


@dataclass(frozen=True, slots=True)
class RunSummary:
    day: date
    equity: float
    due: bool
    orders: int
    estimated_tax: float
    stale: bool
    reason: str
    # Order statuses of the dry-run journal of the same date, if there is one.
    statuses: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.day, date):
            raise TypeError("day must be a date.")
        if isinstance(self.orders, bool) or not isinstance(self.orders, int) or self.orders < 0:
            raise ValueError("orders must be a non-negative integer.")
        if self.statuses is not None:
            object.__setattr__(self, "statuses", dict(self.statuses))


@dataclass(frozen=True, slots=True)
class AssetSummary:
    asset: str
    weight: float
    target_weight: float
    deviation: float
    # Deviation in percentage points per run; None where a run lacks the asset.
    deviations_pp: tuple[float | None, ...]
    # False when the latest run no longer contains the asset.
    in_latest: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "deviations_pp", tuple(self.deviations_pp))

    @property
    def deviation_pp(self) -> float:
        return self.deviation * 100

    @property
    def trend_pp(self) -> tuple[float, float] | None:
        """(first, last) known deviation in percentage points."""
        known = [value for value in self.deviations_pp if value is not None]
        return (known[0], known[-1]) if known else None


@dataclass(frozen=True, slots=True)
class RebalanceSummary:
    start: date
    end: date
    runs: tuple[RunSummary, ...]
    assets: tuple[AssetSummary, ...]
    band: float | None
    every_days: int | None
    max_abs_deviation: float | None
    last_rebalance: date | None
    next_due: date | None
    skipped: int
    skipped_files: tuple[str, ...] = field(default_factory=tuple)
    unreadable_journals: tuple[str, ...] = field(default_factory=tuple)
    # Run-status files of the bot in the period and weekdays without a
    # succeeded run (from the first status file on, today excluded).
    run_statuses: tuple[RunStatusEntry, ...] = field(default_factory=tuple)
    missed_runs: tuple[date, ...] = field(default_factory=tuple)
    # Early warning of the latest dry-run journal that the fixed position cap
    # lies below target + band (see bot.rebalance_bot.position_cap_warning).
    cap_warning: str | None = None

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError("start must not be after end.")
        for name in (
            "runs", "assets", "skipped_files", "unreadable_journals",
            "run_statuses", "missed_runs",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.skipped != len(self.skipped_files):
            raise ValueError("skipped must count skipped_files.")

    @property
    def outside_band(self) -> tuple[AssetSummary, ...]:
        if self.band is None:
            return ()
        return tuple(
            asset
            for asset in self.assets
            if asset.in_latest and abs(asset.deviation) > self.band
        )

    @property
    def stale_runs(self) -> tuple[RunSummary, ...]:
        return tuple(run for run in self.runs if run.stale)


def summarize_reports(
    report_dir: str | Path, days: int = 7, today: date | None = None
) -> RebalanceSummary:
    """Summarize the verified plan reports of the last ``days`` days.

    The window holds ``days`` calendar days ending with ``today``. Plan files
    that fail verification (or lack expected fields) are skipped and counted.
    """
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer.")
    today = today or date.today()
    if isinstance(today, datetime) or not isinstance(today, date):
        raise TypeError("today must be a date.")
    report_dir = Path(report_dir)
    if not report_dir.is_dir():
        raise ValueError(f"Report directory not found: {report_dir}")
    start = today - timedelta(days=days - 1)

    loaded: list[tuple[date, str, dict[str, Any]]] = []
    skipped: list[str] = []
    for path in sorted(report_dir.glob(f"{PLAN_PREFIX}*.json")):
        named = _date_from_name(path.name, PLAN_PREFIX)
        if named is not None and not start <= named <= today:
            continue
        try:
            report = load_rebalance_report(path)
            day = datetime.fromisoformat(report["as_of"]).date()
        except (BacktestReportError, KeyError, TypeError, ValueError):
            skipped.append(path.name)
            continue
        if start <= day <= today:
            loaded.append((day, path.name, report))
    loaded.sort(key=lambda item: (item[0], item[1]))

    runs: list[RunSummary] = []
    reports: list[dict[str, Any]] = []
    unreadable: list[str] = []
    for day, name, report in loaded:
        try:
            _rows(report)
            run = RunSummary(
                day=day,
                equity=float(report["equity"]),
                due=bool(report["due"]),
                orders=len(report["orders"]),
                estimated_tax=float(report["estimated_tax"]),
                stale=bool(report["stale"]),
                reason=str(report["reason"]),
                statuses=_journal_statuses(report_dir, day, unreadable),
            )
        except (KeyError, TypeError, ValueError):
            skipped.append(name)
            continue
        runs.append(run)
        reports.append(report)

    # Today's run may still be going on, so today is never counted as missed.
    health = check_run_health(
        report_dir, datetime.combine(today, time.max), days=days, exclude_today=True
    )
    run_status = {
        "run_statuses": tuple(e for e in health.entries if start <= e.day <= today),
        "missed_runs": health.missed,
    }

    if not reports:
        return RebalanceSummary(
            start=start, end=today, runs=(), assets=(), band=None, every_days=None,
            max_abs_deviation=None, last_rebalance=None, next_due=None,
            skipped=len(skipped), skipped_files=tuple(sorted(skipped)),
            unreadable_journals=tuple(unreadable), **run_status,
        )

    latest = reports[-1]
    latest_rows = _rows(latest)
    names = list(latest_rows)
    for report in reports:
        names.extend(asset for asset in _rows(report) if asset not in names)
    assets = []
    for asset in names:
        per_run = [_rows(report).get(asset) for report in reports]
        last_row = next(row for row in reversed(per_run) if row is not None)
        assets.append(
            AssetSummary(
                asset=asset,
                weight=float(last_row["weight"]),
                target_weight=float(last_row["target_weight"]),
                deviation=float(last_row["deviation"]),
                deviations_pp=tuple(
                    None if row is None else float(row["deviation"]) * 100
                    for row in per_run
                ),
                in_latest=asset in latest_rows,
            )
        )

    rule = latest.get("rule") or {}
    band = rule.get("band")
    every_days = rule.get("every_days")
    last_text = (latest.get("holdings") or {}).get("last_rebalance")
    last_rebalance = date.fromisoformat(last_text) if last_text else None
    next_due = (
        last_rebalance + timedelta(days=int(every_days))
        if last_rebalance is not None and isinstance(every_days, int)
        else None
    )
    return RebalanceSummary(
        start=start,
        end=today,
        runs=tuple(runs),
        assets=tuple(assets),
        band=None if band is None else float(band),
        every_days=every_days if isinstance(every_days, int) else None,
        max_abs_deviation=max(
            abs(float(row["deviation"])) for row in latest_rows.values()
        ) if latest_rows else None,
        last_rebalance=last_rebalance,
        next_due=next_due,
        skipped=len(skipped),
        skipped_files=tuple(sorted(skipped)),
        unreadable_journals=tuple(unreadable),
        cap_warning=_journal_cap_warning(report_dir, runs[-1].day) if runs else None,
        **run_status,
    )


def _journal_cap_warning(report_dir: Path, day: date) -> str | None:
    """The position-cap warning of the journal of ``day``, if it has one.

    A missing or unreadable journal gives None; unreadable journals are
    already listed through the order statuses.
    """
    path = report_dir / f"{JOURNAL_PREFIX}{day.isoformat()}.json"
    try:
        warning = json.loads(path.read_text(encoding="utf-8")).get("position_cap_warning")
        message = warning.get("message") if isinstance(warning, dict) else None
    except (OSError, ValueError, AttributeError):
        return None
    return message if isinstance(message, str) and message else None


def render_markdown(summary: RebalanceSummary) -> str:
    """A short German Markdown page for ``summary``."""
    if not isinstance(summary, RebalanceSummary):
        raise TypeError("summary must be a RebalanceSummary.")
    lines = [
        "# Rebalancing-Wochenübersicht",
        "",
        f"Zeitraum: {summary.start.isoformat()} bis {summary.end.isoformat()} "
        f"({len(summary.runs)} {'Lauf' if len(summary.runs) == 1 else 'Läufe'})",
        "",
    ]
    if not summary.runs:
        lines += ["Keine verifizierten Rebalancing-Berichte im Zeitraum gefunden.", ""]
    else:
        lines += [
            "## Läufe",
            "",
            "| Datum | Depotwert | Fällig | Orders | Geschätzte Steuer | Daten | Dry-Run OK/LIMITED/BLOCKED |",
            "|---|---:|---|---:|---:|---|---|",
        ]
        for run in summary.runs:
            statuses = (
                "kein Journal"
                if run.statuses is None
                else "/".join(str(run.statuses.get(status, 0)) for status in ORDER_STATUSES)
            )
            lines.append(
                f"| {run.day.isoformat()} | {run.equity:,.2f} | "
                f"{'ja' if run.due else 'nein'} | {run.orders} | "
                f"{run.estimated_tax:.2f} | {'veraltet' if run.stale else 'aktuell'} | "
                f"{statuses} |"
            )
        lines += [
            "",
            "## Positionen (letzter Lauf)",
            "",
            "| Asset | Gewicht | Ziel | Abweichung | Trend (erster → letzter) |",
            "|---|---:|---:|---:|---|",
        ]
        for asset in summary.assets:
            trend = asset.trend_pp
            trend_text = "–" if trend is None else f"{trend[0]:+.2f} → {trend[1]:+.2f} pp"
            lines.append(
                f"| {asset.asset} | {asset.weight:.2%} | {asset.target_weight:.2%} | "
                f"{asset.deviation_pp:+.2f} pp | {trend_text} |"
            )
        lines.append("")
        if summary.band is not None and summary.max_abs_deviation is not None:
            lines.append(
                f"Größte Abweichung: {summary.max_abs_deviation * 100:.2f} pp "
                f"(Band {summary.band * 100:.2f} pp)"
            )
        if summary.next_due is not None:
            lines.append(f"Nächstes Rebalancing fällig: {summary.next_due.isoformat()}")
        else:
            lines.append(
                "Nächstes Rebalancing fällig: sofort / unbekannt "
                "(kein letztes Rebalancing hinterlegt)"
            )
        lines.append("")

    if summary.run_statuses or summary.missed_runs:
        lines += [
            "## Lauf-Status des Bots",
            "",
            "| Datum | Ergebnis | Versuche |",
            "|---|---|---:|",
        ]
        for entry in summary.run_statuses:
            outcome = (
                "nicht lesbar" if entry.unreadable
                else "erfolgreich" if entry.succeeded
                else "fehlgeschlagen"
            )
            lines.append(f"| {entry.day.isoformat()} | {outcome} | {entry.attempts} |")
        lines += [
            "",
            "Verpasste Werktage: "
            + (", ".join(day.isoformat() for day in summary.missed_runs) or "keine"),
            "",
        ]

    warnings = []
    if summary.missed_runs:
        warnings.append(
            f"{len(summary.missed_runs)} Werktag(e) ohne erfolgreichen Bot-Lauf: "
            + ", ".join(day.isoformat() for day in summary.missed_runs)
        )
    for run in summary.stale_runs:
        warnings.append(f"Veraltete Kursdaten im Lauf vom {run.day.isoformat()}.")
    if summary.skipped:
        warnings.append(
            f"{summary.skipped} Bericht(e) nicht verifizierbar und übersprungen: "
            + ", ".join(summary.skipped_files)
        )
    for name in summary.unreadable_journals:
        warnings.append(f"Dry-Run-Journal nicht lesbar: {name}")
    if summary.cap_warning:
        warnings.append(summary.cap_warning)
    for asset in summary.outside_band:
        warnings.append(
            f"{asset.asset} liegt außerhalb des Bands ({asset.deviation_pp:+.2f} pp)."
        )
    lines += ["## Warnungen", ""]
    lines += [f"- {warning}" for warning in warnings] or ["- Keine."]
    lines += [
        "",
        "Nur Auswertung: Es wurde keine Order an einen Broker gesendet.",
    ]
    return "\n".join(lines) + "\n"


def _rows(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = report["rows"]
    if not isinstance(rows, list):
        raise TypeError("rows must be a list.")
    result = {}
    for row in rows:
        for key in ("weight", "target_weight", "deviation"):
            float(row[key])
        result[str(row["asset"])] = row
    return result


def _journal_statuses(
    report_dir: Path, day: date, unreadable: list[str]
) -> dict[str, int] | None:
    path = report_dir / f"{JOURNAL_PREFIX}{day.isoformat()}.json"
    if not path.is_file():
        return None
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
        orders = journal["orders"]
        counts = {status: 0 for status in ORDER_STATUSES}
        for order in orders:
            status = str(order["status"])
            counts[status] = counts.get(status, 0) + 1
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        unreadable.append(path.name)
        return None
    return counts


def _date_from_name(name: str, prefix: str) -> date | None:
    stem = name[len(prefix):-len(".json")]
    try:
        return date.fromisoformat(stem)
    except ValueError:
        return None
