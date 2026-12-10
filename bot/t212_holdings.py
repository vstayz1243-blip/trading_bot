"""Read the holdings for the rebalancing plan from Trading 212, read-only.

``ReadOnlyTrading212`` wraps a client and exposes only the two reading
calls the plan needs (positions and account summary); nothing here can
place, change or cancel an order. The existing ``Trading212Client`` only
talks to the Trading 212 demo API, so this reads the demo account; the real
account stays out of reach until that lock is lifted on purpose.

Trading 212 reports one average price per position, not the single
purchases. Each position therefore becomes one lot at its average price
without a purchase date, which makes the tax estimate of a sale only
approximate. The year's used allowance, the loss pot and the date of the
last rebalance cannot be read from the API and come from the holdings file
when it exists.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from backtesting.rebalance import Holdings, Lot, load_holdings_file


class _ReadingClient(Protocol):
    def get_positions(self) -> list[dict[str, Any]]: ...

    def get_account_summary(self) -> dict[str, Any]: ...


class ReadOnlyTrading212:
    """Only the reading calls of a Trading 212 client."""

    __slots__ = ("_client",)

    def __init__(self, client: _ReadingClient) -> None:
        self._client = client

    def get_positions(self) -> list[dict[str, Any]]:
        return self._client.get_positions()

    def get_account_summary(self) -> dict[str, Any]:
        return self._client.get_account_summary()


def _number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Trading 212 returned an invalid {name}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"Trading 212 returned an invalid {name}.")
    return number


def holdings_from_trading212(
    account: ReadOnlyTrading212,
    ticker_map: Mapping[str, str],
    base: Holdings | None = None,
    currency: str = "EUR",
) -> tuple[Holdings, tuple[str, ...]]:
    """Build Holdings from the account; return them and unmapped tickers.

    ``ticker_map`` maps Trading 212 tickers (``IUSAd_EQ``) to the portfolio
    tickers (``IUSA.DE``). Positions of other instruments are left out and
    returned, so the caller can report them. Every mapped position must
    state its currency and be priced in ``currency``; negative cash is an
    error.
    """
    if not isinstance(account, ReadOnlyTrading212):
        raise TypeError("account must be wrapped in ReadOnlyTrading212.")
    summary = account.get_account_summary()
    if not isinstance(summary, dict):
        raise ValueError("Trading 212 returned no account summary.")
    account_currency = str(summary.get("currency", currency)).upper()
    if account_currency != currency:
        raise ValueError(
            f"The account is in {account_currency}, the plan expects {currency}."
        )
    try:
        cash = _number(summary["cash"]["availableToTrade"], "cash")
    except (KeyError, TypeError) as exc:
        raise ValueError("Trading 212 returned no available cash.") from exc
    if cash < 0:
        raise ValueError(
            f"The account shows negative available cash ({cash:.2f}); settle it "
            "before planning."
        )

    lots: dict[str, list[Lot]] = {}
    unmapped = []
    for item in account.get_positions():
        instrument = item.get("instrument") or {}
        ticker = instrument.get("ticker") or item.get("ticker")
        if not isinstance(ticker, str) or not ticker:
            raise ValueError("Trading 212 returned a position without ticker.")
        quantity = _number(item.get("quantity"), f"quantity of {ticker}")
        if quantity <= 0:
            continue
        asset = ticker_map.get(ticker)
        if asset is None:
            unmapped.append(ticker)
            continue
        if not instrument.get("currencyCode"):
            raise ValueError(f"Trading 212 returned no currency for {ticker}.")
        position_currency = str(instrument["currencyCode"]).upper()
        if position_currency != currency:
            raise ValueError(f"{ticker} is priced in {position_currency}, not {currency}.")
        price = _number(
            item.get("averagePricePaid", item.get("averagePrice")),
            f"average price of {ticker}",
        )
        if price <= 0:
            raise ValueError(f"Trading 212 returned no average price for {ticker}.")
        lots.setdefault(asset, []).append(Lot(quantity, price))

    base = base or Holdings(cash=0.0)
    holdings = Holdings(
        cash=cash,
        lots=lots,
        last_rebalance=base.last_rebalance,
        allowance_used=base.allowance_used,
        loss_pot=base.loss_pot,
        taxed_income=base.taxed_income,
    )
    return holdings, tuple(sorted(unmapped))


def trading212_holdings_loader(
    portfolio,
    credentials_path: str | Path = "credentials.json",
    client_factory: Callable[[str], _ReadingClient] | None = None,
) -> Callable[[], Holdings]:
    """A loader for ``run_refresh`` that reads the account on every call.

    The client is created with orders disabled and only used through
    ``ReadOnlyTrading212``. The credentials file is read by the client, not
    here.
    """
    ticker_map = portfolio.trading212_tickers
    if not ticker_map:
        raise ValueError("The portfolio file maps no asset to a Trading 212 ticker.")

    def load() -> Holdings:
        if client_factory is None:
            from client import Trading212Client

            client = Trading212Client(
                credentials_path=str(credentials_path), demo_orders_enabled=False
            )
        else:
            client = client_factory(str(credentials_path))
        try:
            base = (
                load_holdings_file(portfolio.holdings_file)
                if Path(portfolio.holdings_file).exists()
                else None
            )
            holdings, unmapped = holdings_from_trading212(
                ReadOnlyTrading212(client), ticker_map, base
            )
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        if unmapped:
            import logging

            logging.getLogger(__name__).warning(
                "Positionen außerhalb des Portfolios ignoriert: %s", ", ".join(unmapped)
            )
        return holdings

    return load
