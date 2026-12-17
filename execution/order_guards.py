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
   It blocks every write request except a protective stop-loss (a stop
   order with a negative, i.e. selling, quantity; see
   ``KILL_SWITCH_EXEMPT_KINDS``), so a position bought just before the
   switch was set can still be protected. Cancellations stay blocked: the
   executor cancels the protective stop right before a market sell, and a
   cancel let through while that sell is blocked would leave the position
   unprotected.
2. Go-live confirmation: ``execution.live_confirmation`` must find a valid
   confirmation for the account mode and the current limits. It applies to
   every kind, the stop-loss included.
3. Daily notional limit: market/limit orders of one calendar day (local
   time) may not exceed ``SETTINGS.daily_notional_limit`` in total. The
   limit is in the account currency ``ACCOUNT_CURRENCY`` (EUR): the caller
   passes the notional in the instrument's currency together with that
   currency and the FX rate to EUR (EUR per unit of that currency, the
   ``fx_rate_to_account`` of the market data). An order in EUR needs no
   rate; an order with an unknown currency, or in another currency without
   a valid rate, is blocked (fail closed). Orders are tracked in EUR in one
   journal file per day; an order is reserved before the broker call, so an
   order with unclear outcome still counts.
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

# The daily notional limit is kept in this currency.
ACCOUNT_CURRENCY = "EUR"

# Kinds that reduce exposure and therefore do not consume the daily budget.
BUDGET_EXEMPT_KINDS = frozenset({"stop_loss", "cancel"})
ORDER_KINDS = frozenset({"market_buy", "market_sell", "order"}) | BUDGET_EXEMPT_KINDS

# Kinds the kill switch lets through. Only the protective stop-loss: a
# cancel may remove exactly that protection (the executor cancels the stop
# before a market sell), so it stays blocked.
KILL_SWITCH_EXEMPT_KINDS = frozenset({"stop_loss"})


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
        fx_rate_to_eur: float | None = None,
    ) -> None:
        if kind not in ORDER_KINDS:
            raise OrderGuardError(f"Unbekannte Orderart: {kind!r}.")
        if kind not in KILL_SWITCH_EXEMPT_KINDS:
            self.check_kill_switch()
        else:
            self._log_kill_switch_exemption(ticker)
        self.check_confirmation(account_mode)
        self.check_daily_notional(
            kind=kind,
            ticker=ticker,
            quantity=quantity,
            notional=notional,
            reserve=reserve,
            currency=currency,
            fx_rate_to_eur=fx_rate_to_eur,
        )

    # ------------------------------------------------------------------
    # 1. Kill switch
    # ------------------------------------------------------------------

    def kill_switch_active(self) -> bool:
        value = self.environ.get(self.kill_switch_env)
        if value is not None and value.strip() not in ("", "0"):
            return True
        return _path_exists(self.kill_switch_path)

    def _log_kill_switch_exemption(self, ticker: str | None) -> None:
        """Only log; a protective stop-loss is never blocked here, not even
        when the kill-switch state itself cannot be read."""
        try:
            active = self.kill_switch_active()
        except Exception:
            active = True
        if active:
            logger.warning(
                "Kill-Switch aktiv (oder nicht lesbar); schützender "
                "Stop-Loss für %s wird trotzdem zugelassen.",
                ticker,
            )

    def check_kill_switch(self) -> None:
        if self.kill_switch_active():
            raise OrderGuardError(
                "Kill-Switch aktiv (Datei "
                f"{self.kill_switch_path.name} oder {self.kill_switch_env}). "
                "Alle Orders außer schützenden Stop-Loss-Verkäufen sind "
                "gesperrt."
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

    def used_notional(self, day: date | None = None) -> float:
        day = day or self.today()
        return float(self._read_journal(day)["total_notional"])

    @staticmethod
    def notional_in_account_currency(
        notional: Any,
        currency: Any,
        fx_rate_to_eur: Any,
    ) -> float:
        """Convert ``notional`` (in ``currency``) to EUR or raise.

        ``fx_rate_to_eur`` is EUR per unit of ``currency``. EUR needs no
        rate; any other currency without a positive finite rate, and an
        unknown currency, block the order instead of guessing.
        """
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

        code = currency.strip().upper() if isinstance(currency, str) else ""
        if len(code) != 3 or not code.isalpha():
            raise OrderGuardError(
                "Währung des Ordervolumens unbekannt; das Tageslimit in "
                f"{ACCOUNT_CURRENCY} kann nicht geprüft werden. Order gesperrt."
            )
        if code == ACCOUNT_CURRENCY:
            return float(notional)

        if (
            isinstance(fx_rate_to_eur, bool)
            or not isinstance(fx_rate_to_eur, (int, float))
            or not math.isfinite(fx_rate_to_eur)
            or fx_rate_to_eur <= 0
        ):
            raise OrderGuardError(
                f"Kein gültiger Wechselkurs {code}->{ACCOUNT_CURRENCY}; das "
                "Tageslimit kann nicht geprüft werden. Order gesperrt."
            )
        converted = float(notional) * float(fx_rate_to_eur)
        if not math.isfinite(converted) or converted <= 0:
            raise OrderGuardError(
                "Umgerechnetes Ordervolumen ist ungültig. Order gesperrt."
            )
        return converted

    def check_daily_notional(
        self,
        *,
        kind: str,
        ticker: str | None,
        quantity: float | None,
        notional: float | None,
        reserve: bool,
        currency: str | None = None,
        fx_rate_to_eur: float | None = None,
    ) -> None:
        day = self.today()

        if kind in BUDGET_EXEMPT_KINDS:
            # Still fail closed when the journal cannot be read.
            self._read_journal(day)
            return

        original_notional = notional
        notional = self.notional_in_account_currency(
            notional, currency, fx_rate_to_eur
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
                        "currency": ACCOUNT_CURRENCY,
                        "instrument_notional": float(original_notional),
                        "instrument_currency": str(currency).strip().upper(),
                        "fx_rate_to_eur": (
                            None
                            if str(currency).strip().upper() == ACCOUNT_CURRENCY
                            else float(fx_rate_to_eur)
                        ),
                    }
                )
                journal["total_notional"] = used + notional
                self._write_journal(day, journal)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        logger.warning(
            "Tagesvolumen reserviert: %.2f EUR (gesamt heute %.2f von %.2f EUR).",
            notional,
            used + notional,
            self.daily_notional_limit,
        )

    def _ensure_within_limit(self, used: float, notional: float) -> None:
        if used + notional > self.daily_notional_limit + 1e-9:
            raise OrderGuardError(
                "Tageslimit für das Ordervolumen überschritten: "
                f"bereits {used:.2f} {ACCOUNT_CURRENCY}, Order {notional:.2f} "
                f"{ACCOUNT_CURRENCY}, Limit {self.daily_notional_limit:.2f} "
                f"{ACCOUNT_CURRENCY}."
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
    fx_rate_to_eur: float | None = None,
) -> None:
    """Run every additional guard; raise ``OrderGuardError`` to block.

    Must be called immediately before every broker write request. A missing
    guard or any unexpected error inside a check blocks the order.
    ``notional`` is in ``currency``; ``fx_rate_to_eur`` (EUR per unit of
    ``currency``) is required unless ``currency`` is EUR.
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
            fx_rate_to_eur=fx_rate_to_eur,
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
