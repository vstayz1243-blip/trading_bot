"""Missed-run detection for the daily rebalancing bot: read-only.

The bot writes ``<report_dir>/run-status-<YYYY-MM-DD>.json`` after every
scheduled run (``bot/run_guard.py``). ``check_run_health`` reads those files
and answers three questions for a given ``now``:

- When did the last run succeed?
- Which weekdays in the window have no succeeded run (missed weekdays)?
- Is the bot overdue, i.e. have more than ``max_age_weekdays`` (default 2)
  expected runs passed since the last success?

Rules, kept deliberately simple:

- A weekday is *expected* to have a run. Holidays are not known, so a
  market holiday without a run counts as missed.
- Today is expected only once ``run_at`` (default 22:30) plus ``grace``
  (the retry window plus a margin) has passed; before that the run may still
  be going on. ``exclude_today`` drops today in any case (the check a run
  makes before it starts).
- Missed weekdays are only counted from the first run-status file on;
  before it the bot did not write any, so earlier days prove nothing.
- A status file that cannot be read or parsed counts as not succeeded and
  is listed under ``unreadable``.
- No status file at all (or a missing directory) means overdue: no run can
  be shown to have succeeded.

The module only reads files. It lives in ``backtesting`` next to the weekly
summary, which uses it too, so that the summary does not depend on the bot
package; the bot imports it from here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

RUN_STATUS_PREFIX = "run-status-"
DEFAULT_RUN_AT = time(22, 30)
# Two retries 15 minutes apart plus 15 minutes for the run itself.
DEFAULT_GRACE = timedelta(minutes=45)
DEFAULT_WINDOW_DAYS = 7
DEFAULT_MAX_AGE_WEEKDAYS = 2


@dataclass(frozen=True, slots=True)
class RunStatusEntry:
    day: date
    succeeded: bool
    attempts: int
    # File name, when the file could not be read or parsed.
    unreadable: str | None = None


@dataclass(frozen=True, slots=True)
class RunHealth:
    now: datetime
    window_start: date
    # The last weekday a run was expected (None if none yet in the window).
    last_expected: date | None
    last_success: date | None
    missed: tuple[date, ...]
    # Expected weekdays after the last success (all expected ones if none).
    missed_since_success: tuple[date, ...]
    overdue: bool
    # Every status file up to today, oldest first.
    entries: tuple[RunStatusEntry, ...] = field(default_factory=tuple)
    unreadable: tuple[str, ...] = field(default_factory=tuple)
    report_dir_exists: bool = True

    @property
    def has_status_files(self) -> bool:
        return bool(self.entries)

    def message(self) -> str:
        """A short German summary of the result."""
        if not self.report_dir_exists:
            head = "Berichtsordner fehlt: kein erfolgreicher Lauf nachweisbar."
        elif not self.entries:
            head = "Keine Lauf-Status-Dateien gefunden: kein erfolgreicher Lauf nachweisbar."
        elif self.last_success is None:
            head = "Noch kein erfolgreicher Lauf gefunden."
        else:
            head = f"Letzter erfolgreicher Lauf: {self.last_success.isoformat()}."
        lines = [head]
        if self.missed:
            lines.append(
                f"Verpasste Werktage seit {self.window_start.isoformat()}: "
                + ", ".join(day.isoformat() for day in self.missed)
            )
        elif self.entries:
            lines.append(f"Keine verpassten Werktage seit {self.window_start.isoformat()}.")
        if self.unreadable:
            lines.append("Nicht lesbare Status-Dateien: " + ", ".join(self.unreadable))
        lines.append(
            "ÜBERFÄLLIG: der tägliche Dry-Run-Lauf ist ausgeblieben."
            if self.overdue
            else "Status: in Ordnung."
        )
        return "\n".join(lines)


def read_run_statuses(report_dir: str | Path) -> tuple[RunStatusEntry, ...]:
    """All ``run-status-<date>.json`` files of ``report_dir``, oldest first.

    The date comes from the file name. A missing directory gives no entries;
    an unreadable file gives an entry with ``succeeded=False``.
    """
    report_dir = Path(report_dir)
    if not report_dir.is_dir():
        return ()
    entries = []
    for path in sorted(report_dir.glob(f"{RUN_STATUS_PREFIX}*.json")):
        try:
            day = date.fromisoformat(path.name[len(RUN_STATUS_PREFIX):-len(".json")])
        except ValueError:
            continue
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(status, dict):
                raise TypeError("status must be an object")
            attempts = status.get("attempts")
            entries.append(
                RunStatusEntry(
                    day=day,
                    succeeded=status.get("succeeded") is True,
                    attempts=len(attempts) if isinstance(attempts, list) else 0,
                )
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            logger.warning("Lauf-Status nicht lesbar: %s (%s)", path.name, exc)
            entries.append(RunStatusEntry(day=day, succeeded=False, attempts=0, unreadable=path.name))
    return tuple(entries)


def weekdays(start: date, end: date) -> tuple[date, ...]:
    """Monday to Friday from ``start`` to ``end``, both included."""
    days = []
    day = start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return tuple(days)


def last_expected_day(
    now: datetime,
    run_at: time = DEFAULT_RUN_AT,
    grace: timedelta = DEFAULT_GRACE,
    exclude_today: bool = False,
) -> date:
    """The latest day whose run should be finished by ``now`` (may be a weekend)."""
    cutoff = datetime.combine(now.date(), run_at, tzinfo=now.tzinfo) + grace
    if exclude_today or now < cutoff:
        return now.date() - timedelta(days=1)
    return now.date()


def check_run_health(
    report_dir: str | Path,
    now: datetime,
    *,
    run_at: time = DEFAULT_RUN_AT,
    grace: timedelta = DEFAULT_GRACE,
    days: int = DEFAULT_WINDOW_DAYS,
    max_age_weekdays: int = DEFAULT_MAX_AGE_WEEKDAYS,
    exclude_today: bool = False,
) -> RunHealth:
    """Check the run-status files of ``report_dir`` as of ``now``.

    ``days`` calendar days ending today form the window for missed weekdays;
    the last success and the overdue flag look at all status files.
    """
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime.")
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer.")
    if isinstance(max_age_weekdays, bool) or not isinstance(max_age_weekdays, int) or max_age_weekdays < 0:
        raise ValueError("max_age_weekdays must be a non-negative integer.")
    report_dir = Path(report_dir)
    dir_exists = report_dir.is_dir()
    last_day = last_expected_day(now, run_at, grace, exclude_today)
    window_start = now.date() - timedelta(days=days - 1)

    # Ignore files dated after today (clock skew); they prove nothing yet.
    entries = tuple(entry for entry in read_run_statuses(report_dir) if entry.day <= now.date())
    succeeded = {entry.day for entry in entries if entry.succeeded}
    last_success = max(succeeded) if succeeded else None

    if entries:
        first = entries[0].day
        expected = weekdays(max(window_start, first), last_day)
        since = (last_success + timedelta(days=1)) if last_success else first
        missed_since = weekdays(since, last_day)
        missed_since = tuple(day for day in missed_since if day not in succeeded)
    else:
        expected = ()
        missed_since = ()
    missed = tuple(day for day in expected if day not in succeeded)
    overdue = last_success is None or len(missed_since) > max_age_weekdays

    expected_days = weekdays(window_start, last_day)
    return RunHealth(
        now=now,
        window_start=window_start,
        last_expected=expected_days[-1] if expected_days else None,
        last_success=last_success,
        missed=missed,
        missed_since_success=missed_since,
        overdue=overdue,
        entries=entries,
        unreadable=tuple(entry.unreadable for entry in entries if entry.unreadable),
        report_dir_exists=dir_exists,
    )
