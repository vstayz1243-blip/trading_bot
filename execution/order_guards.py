"""Additional order guards for a possible future go-live.

These guards only ever BLOCK. They run in addition to, and after, every
existing safety check (``DRY_RUN``, the demo-only client, the
``demo_orders_enabled`` lock, the persistent execution lock and the risk
limits) and never replace one of them.

``guard_order_submission`` is the single entry point. It is called
immediately before every broker write request:

* ``OrderExecutor`` calls it before each ``place_market_order``,
  ``place_stop_order`` and ``cancel_order`` (check only),
* ``client.trading212.Trading212Client._request`` calls it before every
  non-GET HTTP request (check and reservation of the daily notional),
* the legacy ``trading212.client.Trading212Client`` calls it in ``post``
  and ``delete``.

Guards, in order:

1. Kill switch: the file ``SETTINGS.kill_switch_path`` (default
   ``STOP_TRADING`` in the repository root) exists, or the environment
   variable ``TRADING_BOT_STOP`` is set to anything other than ``""``/``0``.
2. Go-live confirmation: ``execution.live_confirmation`` must find a valid
   confirmation for the account mode and the current limits.
3. Daily notional limit: market/limit orders of one calendar day (local
   time) may not exceed ``SETTINGS.daily_notional_limit`` in total, in the
   account currency (EUR). Each notional (quantity x reference price in the
   instrument's currency) is converted first: EUR as is, GBX (pence) via
   GBP, every other currency only with an explicitly injected ``fx_rate``.
   An unknown currency or a missing rate blocks the order. Orders are
   tracked in one journal file per day; an order is reserved before the
   broker call, so an order with unclear outcome still counts.
   Protective stop-loss sells and cancellations do not consume the budget
   (they reduce exposure; blocking them could leave a position unprotected),
   but they still require a readable journal.

Every unexpected error inside a check blocks the order (fail closed).
"""

import fcntl
import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from config.settings import SETTINGS
from execution.live_confirmation import (
    LiveConfirmationError,
    current_limits_snapshot,
    load_and_validate,
)


logger = logging.getLogger(__name__)

KILL_SWITCH_ENV = "TRADING_BOT_STOP"
DEMO_BASE_URL = "https://demo.trading212.com/api/v0"

# Kinds that reduce exposure and therefore do not consume the daily budget.
BUDGET_EXEMPT_KINDS = frozenset({"stop_loss", "cancel"})
ORDER_KINDS = frozenset({"market_buy", "market_sell", "order"}) | BUDGET_EXEMPT_KINDS

ACCOUNT_CURRENCY = "EUR"
# Minor units quoted by Trading 212: (major currency, units per major unit).
MINOR_CURRENCIES = {"GBX": ("GBP", 100.0)}


class OrderGuardError(RuntimeError):
    """An additional order guard blocked the order."""


def _path_exists(path: Path) -> bool:
    """Like ``os.path.lexists`` but fail closed.

    ``os.path.lexists`` returns False on permission or I/O errors; here only
    a definite "does not exist" counts as absent, every other error raises.
    """
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def account_mode_for(base_url: Any) -> str:
    """``demo`` for the Trading-212 demo API, otherwise ``live``."""
    if isinstance(base_url, str) and base_url.rstrip("/") == DEMO_BASE_URL:
        return "demo"
    return "live"


def classify_broker_write(
    method: str,
    endpoint: str,
    payload: Any = None,
) -> str:
    """Classify a broker write request for the guards.

    Only a DELETE of a single order is a cancellation and only a stop order
    with a negative (selling) quantity is a protective stop-loss. Everything
    else is an ``order`` that needs a known notional.
    """
    method = str(method).upper()
    path = "/" + str(endpoint).split("?", 1)[0].strip("/")
    if "://" in str(endpoint):
        return "order"

    if method == "DELETE" and path.startswith("/equity/orders/"):
        order_id = path.rsplit("/", 1)[-1]
        if order_id.isdigit():
            return "cancel"

    if method == "POST" and path == "/equity/orders/stop":
        quantity = payload.get("quantity") if isinstance(payload, dict) else None
        if (
            not isinstance(quantity, bool)
            and isinstance(quantity, (int, float))
            and math.isfinite(quantity)
            and quantity < 0
        ):
            return "stop_loss"

    return "order"


@dataclass
class OrderGuard:
    """Kill switch, go-live confirmation and daily notional limit."""

    kill_switch_path: Path
    confirmation_path: Path
    journal_dir: Path
    daily_notional_limit: float
    kill_switch_env: str = KILL_SWITCH_ENV
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    today: Callable[[], date] = field(
        default_factory=lambda: (lambda: datetime.now().astimezone().date())
    )
    limits_snapshot: Callable[[], dict[str, float]] | None = None
    account_currency: str = ACCOUNT_CURRENCY
    # Account-currency units per one unit of a foreign currency, or None if
    # unknown. Without it only orders in the account currency pass.
    fx_rate: Callable[[str], float | None] | None = None

    def __post_init__(self) -> None:
        self.kill_switch_path = Path(self.kill_switch_path)
        self.confirmation_path = Path(self.confirmation_path)
        self.journal_dir = Path(self.journal_dir)
        limit = self.daily_notional_limit
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("daily_notional_limit must be positive and finite.")
        self.daily_notional_limit = float(limit)
        if not isinstance(self.account_currency, str) or not self.account_currency.strip():
            raise ValueError("account_currency must be a currency code.")
        self.account_currency = self.account_currency.strip().upper()

    @classmethod
    def from_settings(cls, settings: Any = SETTINGS) -> "OrderGuard":
        return cls(
            kill_switch_path=Path(settings.kill_switch_path),
            confirmation_path=Path(settings.live_confirmation_path),
            journal_dir=Path(settings.daily_notional_journal_dir),
            daily_notional_limit=settings.daily_notional_limit,
        )

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def check(
        self,
        *,
        kind: str,
        ticker: str | None,
        quantity: float | None,
        notional: float | None,
        account_mode: str,
        reserve: bool,
        currency: str | None = None,
    ) -> None:
        if kind not in ORDER_KINDS:
            raise OrderGuardError(f"Unbekannte Orderart: {kind!r}.")
        self.check_kill_switch()
        self.check_confirmation(account_mode)
        self.check_daily_notional(
            kind=kind,
            ticker=ticker,
            quantity=quantity,
            notional=notional,
            reserve=reserve,
            currency=currency,
        )

    # ------------------------------------------------------------------
    # 1. Kill switch
    # ------------------------------------------------------------------

    def kill_switch_active(self) -> bool:
        value = self.environ.get(self.kill_switch_env)
        if value is not None and value.strip() not in ("", "0"):
            return True
        return _path_exists(self.kill_switch_path)

    def check_kill_switch(self) -> None:
        if self.kill_switch_active():
            raise OrderGuardError(
                "Kill-Switch aktiv (Datei "
                f"{self.kill_switch_path.name} oder {self.kill_switch_env}). "
                "Alle Orders sind gesperrt."
            )

    # ------------------------------------------------------------------
    # 2. Go-live confirmation
    # ------------------------------------------------------------------

    def _limits(self) -> dict[str, float]:
        if self.limits_snapshot is not None:
            return self.limits_snapshot()
        return current_limits_snapshot(self.daily_notional_limit)

    def check_confirmation(self, account_mode: str) -> None:
        try:
            load_and_validate(
                self.confirmation_path,
                account_mode,
                self._limits(),
                self.today(),
            )
        except LiveConfirmationError as exc:
            raise OrderGuardError(str(exc)) from exc

    # ------------------------------------------------------------------
    # 3. Daily notional limit
    # ------------------------------------------------------------------

    def journal_path(self, day: date) -> Path:
        return self.journal_dir / f"{day.isoformat()}.json"

    def _read_journal(self, day: date) -> dict[str, Any]:
        path = self.journal_path(day)
        if not _path_exists(path):
            return {"date": day.isoformat(), "total_notional": 0.0, "orders": []}

        try:
            with path.open("r", encoding="utf-8") as file:
                journal = json.load(file)
        except (OSError, ValueError) as exc:
            raise OrderGuardError(
                "Tagesjournal für das Ordervolumen kann nicht gelesen werden. "
                "Orders bleiben gesperrt."
            ) from exc

        total = journal.get("total_notional") if isinstance(journal, dict) else None
        if (
            not isinstance(journal, dict)
            or journal.get("date") != day.isoformat()
            or not isinstance(journal.get("orders"), list)
            or isinstance(total, bool)
            or not isinstance(total, (int, float))
            or not math.isfinite(total)
            or total < 0
        ):
            raise OrderGuardError(
                "Tagesjournal für das Ordervolumen ist ungültig. "
                "Orders bleiben gesperrt."
            )
        return journal

    def _write_journal(self, day: date, journal: dict[str, Any]) -> None:
        path = self.journal_path(day)
        temporary = path.with_name(f"{path.name}.tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(journal, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)

    def to_account_currency(self, notional: float, currency: Any) -> float:
        """``notional`` in ``currency`` converted to the account currency.

        Raises ``OrderGuardError`` if the currency is unknown or no valid
        exchange rate is available (fail closed).
        """
        if not isinstance(currency, str) or not currency.strip():
            raise OrderGuardError(
                "Währung des Instruments unbekannt; das Tageslimit in "
                f"{self.account_currency} kann nicht geprüft werden. Order gesperrt."
            )
        code = currency.strip().upper()
        if code in MINOR_CURRENCIES:
            code, units = MINOR_CURRENCIES[code]
            notional = notional / units
        if code == self.account_currency:
            return float(notional)

        rate = self.fx_rate(code) if self.fx_rate is not None else None
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(rate)
            or rate <= 0
        ):
            raise OrderGuardError(
                f"Kein gültiger Wechselkurs {code}/{self.account_currency}; "
                "das Tageslimit kann nicht geprüft werden. Order gesperrt."
            )
        return float(notional) * float(rate)

    def used_notional(self, day: date | None = None) -> float:
        day = day or self.today()
        return float(self._read_journal(day)["total_notional"])

    def check_daily_notional(
        self,
        *,
        kind: str,
        ticker: str | None,
        quantity: float | None,
        notional: float | None,
        reserve: bool,
        currency: str | None = None,
    ) -> None:
        day = self.today()

        if kind in BUDGET_EXEMPT_KINDS:
            # Still fail closed when the journal cannot be read.
            self._read_journal(day)
            return

        if (
            isinstance(notional, bool)
            or not isinstance(notional, (int, float))
            or not math.isfinite(notional)
            or notional <= 0
        ):
            raise OrderGuardError(
                "Ordervolumen unbekannt oder ungültig; das Tageslimit kann "
                "nicht geprüft werden. Order gesperrt."
            )
        original_notional = float(notional)
        notional = self.to_account_currency(original_notional, currency)
        if not math.isfinite(notional) or notional <= 0:
            raise OrderGuardError(
                "Ordervolumen nach Umrechnung ungültig. Order gesperrt."
            )

        if not reserve:
            self._ensure_within_limit(self.used_notional(day), notional)
            return

        self.journal_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.journal_dir / ".lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                journal = self._read_journal(day)
                used = float(journal["total_notional"])
                self._ensure_within_limit(used, notional)
                journal["orders"].append(
                    {
                        "at": datetime.now(timezone.utc).isoformat(),
                        "kind": kind,
                        "ticker": ticker,
                        "quantity": quantity,
                        "notional": notional,
                        "currency": self.account_currency,
                        "instrument_notional": original_notional,
                        "instrument_currency": str(currency).strip().upper(),
                    }
                )
                journal["total_notional"] = used + notional
                self._write_journal(day, journal)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        logger.warning(
            "Tagesvolumen reserviert: %.2f %s (gesamt heute %.2f von %.2f).",
            notional,
            self.account_currency,
            used + notional,
            self.daily_notional_limit,
        )

    def _ensure_within_limit(self, used: float, notional: float) -> None:
        if used + notional > self.daily_notional_limit + 1e-9:
            raise OrderGuardError(
                "Tageslimit für das Ordervolumen überschritten: "
                f"bereits {used:.2f}, Order {notional:.2f}, "
                f"Limit {self.daily_notional_limit:.2f} {self.account_currency}."
            )


def guard_order_submission(
    guard: Any,
    *,
    kind: str,
    ticker: str | None,
    quantity: float | None,
    notional: float | None,
    account_mode: str,
    reserve: bool,
    currency: str | None = None,
) -> None:
    """Run every additional guard; raise ``OrderGuardError`` to block.

    Must be called immediately before every broker write request. A missing
    guard or any unexpected error inside a check blocks the order.
    ``currency`` is the currency of ``notional`` (the instrument's).
    """
    try:
        if guard is None:
            raise OrderGuardError("Kein Order-Guard konfiguriert. Order gesperrt.")
        guard.check(
            kind=kind,
            ticker=ticker,
            quantity=quantity,
            notional=notional,
            account_mode=account_mode,
            reserve=reserve,
            currency=currency,
        )
    except OrderGuardError as exc:
        logger.error("ORDER BLOCKIERT (%s): %s", kind, exc)
        raise
    except Exception as exc:
        logger.error(
            "ORDER BLOCKIERT (%s): Sicherheitsprüfung fehlgeschlagen: %s",
            kind,
            type(exc).__name__,
        )
        raise OrderGuardError(
            "Sicherheitsprüfung konnte nicht durchgeführt werden. Order gesperrt."
        ) from exc
