"""Retry, run status and local notification for the daily rebalancing run.

A run that fails because the network is down (no WLAN, Trading 212 or
Yahoo unreachable, empty price download) is tried again after a delay.
Every other error, above all the dry-run safety check, fails at once.
After the last attempt the outcome is written to a status file and, on a
failure, shown as a local macOS notification. Nothing leaves the Mac: the
notifier calls ``osascript`` and nothing else.
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import subprocess
import sys
import urllib.error
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

DEFAULT_RETRIES = 2
DEFAULT_RETRY_DELAY_MINUTES = 15.0
NOTIFICATION_TITLE = "Trading Bot"
MAX_MESSAGE_LENGTH = 200

# Messages of backtesting.data_provider when a download returns nothing,
# which is what yfinance does without a network connection.
EMPTY_DOWNLOAD_MESSAGES = (
    "No historical data returned",
    "No usable historical data",
    "No valid historical bars returned",
)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_transient_single(exc: BaseException) -> bool:
    from client.exceptions import (
        Trading212APIError,
        Trading212ConnectionError,
        Trading212OrderStatusUnknown,
    )

    if isinstance(exc, Trading212OrderStatusUnknown):
        # Only a write request raises it; its outcome is unknown, so never
        # repeat it blindly.
        return False
    if isinstance(exc, Trading212ConnectionError):
        return True
    if isinstance(exc, Trading212APIError):
        return "Rate-Limit" in str(exc)
    if isinstance(exc, (TimeoutError, ConnectionError, socket.gaierror, urllib.error.URLError)):
        return True
    try:
        import requests
    except ImportError:  # pragma: no cover - requests is a dependency
        requests = None
    if requests is not None and isinstance(
        exc, (requests.ConnectionError, requests.Timeout)
    ):
        return True
    module = type(exc).__module__ or ""
    if module.split(".")[0] == "curl_cffi":
        # yfinance downloads through curl_cffi; its errors are network errors.
        return True
    if type(exc) is ValueError and str(exc).startswith(EMPTY_DOWNLOAD_MESSAGES):
        return True
    return False


def is_transient(exc: BaseException) -> bool:
    """True if ``exc`` (or an error it came from) looks like a network outage.

    Safety aborts (``RuntimeError``) are never transient, even when caused
    by a network error.
    """
    if isinstance(exc, RuntimeError):
        return False
    return any(_is_transient_single(error) for error in _chain(exc))


def _short(text: str, limit: int = MAX_MESSAGE_LENGTH) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def attempt_record(
    number: int, started: datetime, finished: datetime, error: BaseException | None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "attempt": number,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "succeeded": error is None,
    }
    if error is not None:
        record["error_type"] = type(error).__name__
        record["error"] = _short(str(error))
        record["transient"] = is_transient(error)
    return record


def write_run_status(
    report_dir: Path,
    day: datetime,
    attempts: list[dict[str, Any]],
    journal: Path | None,
) -> Path:
    """Write ``run-status-<date>.json`` with every attempt of the run."""
    succeeded = bool(attempts) and attempts[-1]["succeeded"]
    status = {
        "date": day.date().isoformat(),
        "succeeded": succeeded,
        "attempts": attempts,
        "journal": str(journal) if journal is not None else None,
        "dry_run": True,
        "orders_submitted": False,
    }
    path = Path(report_dir) / f"run-status-{day.date().isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


class Notifier(Protocol):
    def notify(self, title: str, message: str) -> None: ...


class NullNotifier:
    def notify(self, title: str, message: str) -> None:
        return None


class MacNotifier:
    """Local macOS notification through ``osascript``; a no-op elsewhere."""

    def __init__(self, runner=subprocess.run, which=shutil.which, platform: str | None = None):
        self.runner = runner
        self.which = which
        self.platform = sys.platform if platform is None else platform

    def notify(self, title: str, message: str) -> None:
        if self.platform != "darwin":
            return
        osascript = self.which("osascript")
        if osascript is None:
            return
        # Title and message go in as arguments, never into the script text.
        self.runner(
            [
                osascript,
                "-e", "on run argv",
                "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
                "-e", "end run",
                _short(title, 80),
                _short(message),
            ],
            check=False,
            capture_output=True,
            timeout=10,
        )


def safe_notify(notifier: Notifier, title: str, message: str) -> None:
    """Notify, but never let a notification error replace the real outcome."""
    try:
        notifier.notify(title, message)
    except Exception:  # noqa: BLE001 - a broken notifier must not mask the run
        logger.warning("Benachrichtigung fehlgeschlagen.", exc_info=True)
