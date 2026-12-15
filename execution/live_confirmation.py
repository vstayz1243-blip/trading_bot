"""One-time go-live confirmation for non-dry-run orders.

A non-dry-run order additionally requires a local confirmation file
(default ``live_confirmation.json`` in the repository root, git-ignored).
It records the date, the account mode and the exact limits it was confirmed
for. If the file is missing, malformed, for another account mode, or the
current limits differ from the confirmed ones, every order is blocked.

The file is only created by the interactive CLI below, which requires the
operator to type an exact phrase::

    .venv/bin/python -m execution.live_confirmation --account-mode demo

Creating the file does NOT enable order execution: ``DRY_RUN`` and
``demo_orders_enabled`` stay locked in ``config/settings.py``. The file is
one more condition, never a replacement for the existing ones.
"""

import argparse
import json
import math
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config.risk_limits import PORTFOLIO_RISK_LIMITS, RISK_LIMITS
from config.settings import SETTINGS


CONFIRMATION_VERSION = 1
ACCOUNT_MODES = ("demo", "live")


class LiveConfirmationError(RuntimeError):
    """The go-live confirmation is missing, invalid or out of date."""


def expected_phrase(account_mode: str) -> str:
    """Return the exact phrase that must be typed for ``account_mode``."""
    if account_mode not in ACCOUNT_MODES:
        raise ValueError(f"Unbekannter Kontomodus: {account_mode!r}")
    return f"ICH GEBE ECHTE ORDERS IM {account_mode.upper()}-KONTO FREI"


def current_limits_snapshot(
    daily_notional_limit: float | None = None,
) -> dict[str, float]:
    """The limits a confirmation is bound to; any change invalidates it."""
    if daily_notional_limit is None:
        daily_notional_limit = SETTINGS.daily_notional_limit
    return {
        "min_confidence": float(RISK_LIMITS.min_confidence),
        "max_order_value": float(RISK_LIMITS.max_order_value),
        "max_position_value": float(RISK_LIMITS.max_position_value),
        "portfolio_max_order_pct": float(PORTFOLIO_RISK_LIMITS.max_order_pct),
        "portfolio_max_position_over_target": float(
            PORTFOLIO_RISK_LIMITS.max_position_over_target
        ),
        "portfolio_max_order_value": float(
            PORTFOLIO_RISK_LIMITS.max_order_value
        ),
        "portfolio_max_position_value": float(
            PORTFOLIO_RISK_LIMITS.max_position_value
        ),
        "daily_notional_limit": float(daily_notional_limit),
    }


def build_confirmation(
    account_mode: str,
    limits: dict[str, float],
    today: date,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build the confirmation record (no file access)."""
    if account_mode not in ACCOUNT_MODES:
        raise ValueError(f"Unbekannter Kontomodus: {account_mode!r}")
    return {
        "version": CONFIRMATION_VERSION,
        "confirmed_on": today.isoformat(),
        "confirmed_at": (now or datetime.now(timezone.utc)).isoformat(),
        "account_mode": account_mode,
        "phrase": expected_phrase(account_mode),
        "limits": dict(limits),
    }


def validate_confirmation(
    record: Any,
    account_mode: str,
    limits: dict[str, float],
    today: date,
) -> None:
    """Raise ``LiveConfirmationError`` unless ``record`` confirms exactly
    ``account_mode`` and ``limits``."""
    if not isinstance(record, dict):
        raise LiveConfirmationError("Go-Live-Bestätigung ist kein JSON-Objekt.")

    if record.get("version") != CONFIRMATION_VERSION:
        raise LiveConfirmationError("Go-Live-Bestätigung hat eine unbekannte Version.")

    if account_mode not in ACCOUNT_MODES:
        raise LiveConfirmationError(f"Unbekannter Kontomodus: {account_mode!r}")

    if record.get("account_mode") != account_mode:
        raise LiveConfirmationError(
            "Go-Live-Bestätigung gilt nicht für den Kontomodus "
            f"{account_mode!r}."
        )

    if record.get("phrase") != expected_phrase(account_mode):
        raise LiveConfirmationError("Go-Live-Bestätigung enthält nicht die exakte Phrase.")

    confirmed_on = record.get("confirmed_on")
    try:
        confirmed_date = date.fromisoformat(confirmed_on)
    except (TypeError, ValueError) as exc:
        raise LiveConfirmationError(
            "Go-Live-Bestätigung hat kein gültiges Datum."
        ) from exc

    if confirmed_date > today:
        raise LiveConfirmationError("Go-Live-Bestätigung ist in der Zukunft datiert.")

    confirmed_limits = record.get("limits")
    if not isinstance(confirmed_limits, dict):
        raise LiveConfirmationError("Go-Live-Bestätigung enthält keine Limits.")

    for name, value in confirmed_limits.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise LiveConfirmationError(
                f"Go-Live-Bestätigung enthält einen ungültigen Limitwert: {name}."
            )

    normalized = {name: float(value) for name, value in confirmed_limits.items()}
    if normalized != {name: float(value) for name, value in limits.items()}:
        raise LiveConfirmationError(
            "Die aktuellen Limits weichen von den bestätigten Limits ab. "
            "Eine neue Go-Live-Bestätigung ist erforderlich."
        )


def load_and_validate(
    path: str | Path,
    account_mode: str,
    limits: dict[str, float],
    today: date,
) -> dict[str, Any]:
    """Read the confirmation file and validate it; fail closed on any error."""
    path = Path(path)
    try:
        if not path.is_file():
            raise LiveConfirmationError(
                "Keine Go-Live-Bestätigung vorhanden. Orders bleiben gesperrt."
            )
        with path.open("r", encoding="utf-8") as file:
            record = json.load(file)
    except LiveConfirmationError:
        raise
    except (OSError, ValueError) as exc:
        raise LiveConfirmationError(
            "Go-Live-Bestätigung kann nicht gelesen werden. Orders bleiben gesperrt."
        ) from exc

    validate_confirmation(record, account_mode, limits, today)
    return record


def write_confirmation(path: str | Path, record: dict[str, Any]) -> None:
    """Write the confirmation atomically. Refuses to overwrite a file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"{path} existiert bereits. Zum Erneuern zuerst manuell löschen."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def main(
    argv: list[str] | None = None,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
    is_interactive: Callable[[], bool] | None = None,
    today: date | None = None,
) -> int:
    """Interactive CLI that creates the go-live confirmation file."""
    parser = argparse.ArgumentParser(
        description=(
            "Erstellt die einmalige Go-Live-Bestätigung. Aktiviert KEINE "
            "Orderausführung: DRY_RUN bleibt in config/settings.py gesperrt."
        )
    )
    parser.add_argument("--account-mode", choices=ACCOUNT_MODES, required=True)
    parser.add_argument("--path", default=SETTINGS.live_confirmation_path)
    args = parser.parse_args(argv)

    interactive = is_interactive or (lambda: sys.stdin.isatty())
    if not interactive():
        output("Abbruch: Die Bestätigung muss interaktiv eingegeben werden.")
        return 2

    limits = current_limits_snapshot()
    phrase = expected_phrase(args.account_mode)

    output(f"Kontomodus: {args.account_mode}")
    output("Bestätigte Limits:")
    for name, value in limits.items():
        output(f"  {name}: {value}")
    output("Zum Bestätigen exakt folgende Phrase eintippen:")
    output(f"  {phrase}")

    typed = input_fn("> ")
    if typed != phrase:
        output("Phrase stimmt nicht überein. Es wurde nichts geschrieben.")
        return 1

    record = build_confirmation(
        args.account_mode,
        limits,
        today or datetime.now().astimezone().date(),
    )
    try:
        write_confirmation(args.path, record)
    except (OSError, FileExistsError) as exc:
        output(f"Bestätigung nicht geschrieben: {exc}")
        return 1

    output(f"Go-Live-Bestätigung geschrieben: {args.path}")
    output("Hinweis: DRY_RUN bleibt aktiv; diese Datei allein sendet keine Order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
