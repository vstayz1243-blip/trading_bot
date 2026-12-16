"""End-to-end buy/sell cycle against a simulated Trading-212 demo server.

The real ``Trading212Client`` (HTTP layer, order guards, daily journal), the
real ``OrderGuard`` and the real ``OrderExecutor`` (``dry_run=False``) run
together. Only the HTTP transport is replaced: a ``requests`` adapter mounted
on the client's session answers like the demo API and keeps positions and
pending orders in memory. No request ever leaves the process.
"""

import json
from datetime import date
from typing import Any

import pytest
import requests

from client.trading212 import DEMO_BASE_URL, Trading212Client
from execution.live_confirmation import build_confirmation, current_limits_snapshot
from execution.order_executor import OrderExecutionError, OrderExecutor
from execution.order_guards import OrderGuard, OrderGuardError
from strategy.decision import Action, TradingDecision


TODAY = date(2026, 12, 16)
TICKER = "AAPL_US_EQ"
DAILY_LIMIT = 1000.0


class FakeDemoServer(requests.adapters.BaseAdapter):
    """In-memory stand-in for the Trading-212 demo API.

    Market orders fill immediately at the current price; stop orders stay
    ``NEW`` until ``move_price`` drops the price to or below the stop.
    """

    def __init__(self, prices: dict[str, float]):
        super().__init__()
        self.prices = dict(prices)
        self.positions: dict[str, dict[str, float]] = {}
        self.orders: list[dict[str, Any]] = []
        self.writes: list[tuple[str, str, Any]] = []
        self._next_id = 1000

    # -- simulation helpers -------------------------------------------

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _fill(self, ticker: str, quantity: float) -> None:
        price = self.prices[ticker]
        position = self.positions.get(ticker)
        if position is None:
            if quantity < 0:
                raise AssertionError("Short selling is not simulated.")
            self.positions[ticker] = {
                "quantity": quantity,
                "averagePrice": price,
            }
            return
        new_quantity = position["quantity"] + quantity
        if new_quantity < -1e-9:
            raise AssertionError("Sold more than the position holds.")
        if quantity > 0:
            position["averagePrice"] = (
                position["averagePrice"] * position["quantity"] + price * quantity
            ) / new_quantity
        position["quantity"] = new_quantity
        if new_quantity <= 1e-9:
            del self.positions[ticker]

    def move_price(self, ticker: str, price: float) -> None:
        """Set a new price and trigger every stop at or above it."""
        self.prices[ticker] = price
        for order in list(self.orders):
            if order["ticker"] == ticker and price <= order["stopPrice"]:
                self.orders.remove(order)
                self._fill(ticker, order["quantity"])

    def stops(self, ticker: str = TICKER) -> list[dict[str, Any]]:
        return [o for o in self.orders if o["ticker"] == ticker]

    # -- HTTP ---------------------------------------------------------

    def send(self, request, **kwargs):
        path = request.path_url.split("/api/v0", 1)[1]
        body = json.loads(request.body) if request.body else None
        method = request.method

        if method != "GET":
            self.writes.append((method, path, body))

        if method == "GET" and path == "/equity/positions":
            return self._json(
                [
                    {
                        "ticker": ticker,
                        "quantity": pos["quantity"],
                        "averagePrice": pos["averagePrice"],
                        "currentPrice": self.prices[ticker],
                    }
                    for ticker, pos in self.positions.items()
                ]
            )
        if method == "GET" and path == "/equity/orders":
            return self._json([dict(order) for order in self.orders])
        if method == "POST" and path == "/equity/orders/market":
            self._fill(body["ticker"], body["quantity"])
            return self._json(
                {
                    "id": self._new_id(),
                    "ticker": body["ticker"],
                    "type": "MARKET",
                    "status": "FILLED",
                    "quantity": body["quantity"],
                }
            )
        if method == "POST" and path == "/equity/orders/stop":
            order = {
                "id": self._new_id(),
                "ticker": body["ticker"],
                "type": "STOP",
                "status": "NEW",
                "side": "SELL" if body["quantity"] < 0 else "BUY",
                "quantity": body["quantity"],
                "filledQuantity": 0,
                "stopPrice": body["stopPrice"],
            }
            self.orders.append(order)
            return self._json(dict(order))
        if method == "DELETE" and path.startswith("/equity/orders/"):
            order_id = int(path.rsplit("/", 1)[1])
            self.orders = [o for o in self.orders if o["id"] != order_id]
            return self._json(None, status=200, empty=True)
        return self._json({"error": f"unexpected {method} {path}"}, status=404)

    def _json(self, payload, status=200, empty=False):
        response = requests.Response()
        response.status_code = status
        response._content = b"" if empty else json.dumps(payload).encode()
        response.headers["Content-Type"] = "application/json"
        return response

    def close(self):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("TRADING_BOT_STOP", raising=False)

    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"key": "test-key", "secret": "test-secret"}))

    confirmation = tmp_path / "live_confirmation.json"
    guard = OrderGuard(
        kill_switch_path=tmp_path / "STOP_TRADING",
        confirmation_path=confirmation,
        journal_dir=tmp_path / "daily_notional",
        daily_notional_limit=DAILY_LIMIT,
        environ={},
        today=lambda: TODAY,
    )
    confirmation.write_text(
        json.dumps(
            build_confirmation(
                "demo", current_limits_snapshot(DAILY_LIMIT), TODAY
            )
        )
    )

    client = Trading212Client(
        credentials_path=str(credentials),
        base_url=DEMO_BASE_URL,
        max_retries=0,
        demo_orders_enabled=True,
        order_guard=guard,
    )
    server = FakeDemoServer({TICKER: 100.0, "MSFT_US_EQ": 400.0})
    client.session.mount("https://", server)

    executor = OrderExecutor(
        client,
        dry_run=False,
        position_wait_attempts=1,
        position_wait_interval=0,
        state_path=tmp_path / "order_execution_state.json",
        order_guard=guard,
    )

    class Env:
        pass

    e = Env()
    e.tmp_path = tmp_path
    e.guard = guard
    e.client = client
    e.server = server
    e.executor = executor
    e.state_path = tmp_path / "order_execution_state.json"
    return e


def decision(action, quantity, price=100.0, ticker=TICKER):
    return TradingDecision(
        ticker=ticker,
        action=action,
        confidence=0.9,
        reason="test",
        current_price=price,
        quantity=quantity,
    )


# ----------------------------------------------------------------------
# Happy path: buy, partial sell, full sell
# ----------------------------------------------------------------------

def test_buy_places_position_and_verified_stop_loss(env):
    result = env.executor.execute(decision(Action.BUY, 2))

    assert result["status"] == "EXECUTED_AND_PROTECTED"
    assert env.server.positions[TICKER]["quantity"] == 2
    [stop] = env.server.stops()
    assert stop["quantity"] == -2
    assert stop["stopPrice"] == pytest.approx(95.0)
    assert result["stop_loss"]["status"] == "VERIFIED"
    # The buy counts towards the daily limit, the stop does not.
    assert env.guard.used_notional(TODAY) == pytest.approx(200.0)
    assert not env.state_path.exists()


def test_full_cycle_buy_partial_sell_full_sell(env):
    env.executor.execute(decision(Action.BUY, 3))
    first_stop_id = env.server.stops()[0]["id"]

    partial = env.executor.execute(decision(Action.SELL, 1, price=105.0))

    assert partial["status"] == "EXECUTED_AND_PROTECTED"
    assert partial["remaining_quantity"] == pytest.approx(2)
    assert env.server.positions[TICKER]["quantity"] == pytest.approx(2)
    [new_stop] = env.server.stops()
    assert new_stop["id"] != first_stop_id
    assert new_stop["quantity"] == pytest.approx(-2)

    full = env.executor.execute(decision(Action.SELL, 2, price=105.0))

    assert full["status"] == "EXECUTED"
    assert full["remaining_quantity"] == 0.0
    assert TICKER not in env.server.positions
    assert env.server.stops() == []
    assert not env.state_path.exists()

    kinds = [(m, p) for m, p, _ in env.server.writes]
    assert kinds == [
        ("POST", "/equity/orders/market"),       # buy 3
        ("POST", "/equity/orders/stop"),         # stop for 3
        ("DELETE", f"/equity/orders/{first_stop_id}"),
        ("POST", "/equity/orders/market"),       # sell 1
        ("POST", "/equity/orders/stop"),         # stop for remaining 2
        ("DELETE", f"/equity/orders/{new_stop['id']}"),
        ("POST", "/equity/orders/market"),       # sell 2
    ]
    # Sells count towards the daily notional too: 300 + 105 + 210.
    assert env.guard.used_notional(TODAY) == pytest.approx(615.0)


def test_sell_after_stop_loss_triggered_finds_no_position(env):
    env.executor.execute(decision(Action.BUY, 2))
    env.server.move_price(TICKER, 90.0)  # below the 95.0 stop

    assert TICKER not in env.server.positions
    with pytest.raises(OrderExecutionError, match="Keine Position"):
        env.executor.execute(decision(Action.SELL, 2, price=90.0))
    # Nothing was sent and no lock remains: the stop already closed it.
    assert len(env.server.writes) == 2
    assert not env.state_path.exists()


def test_second_buy_of_an_existing_position_is_blocked(env):
    env.executor.execute(decision(Action.BUY, 1))

    with pytest.raises(OrderExecutionError, match="bereits eine Position"):
        env.executor.execute(decision(Action.BUY, 1))
    assert len(env.server.writes) == 2


def test_sell_more_than_held_is_blocked_before_any_write(env):
    env.executor.execute(decision(Action.BUY, 1))

    with pytest.raises(OrderExecutionError, match="überschreitet"):
        env.executor.execute(decision(Action.SELL, 5))
    assert len(env.server.writes) == 2
    assert len(env.server.stops()) == 1


def test_partial_sell_leaves_lock_when_new_stop_would_be_above_price(env):
    """After a drop below the stop level of the average price, the remainder
    cannot get a new stop: the sell goes through, the lock stays set."""
    env.executor.execute(decision(Action.BUY, 3))
    # Price falls to 96: still above the old stop (95) but the new stop
    # (also 95, from the average price) must be below the current price,
    # so move just above the stop to keep it untriggered.
    env.server.stops()[0]["stopPrice"] = 90.0  # widen the existing stop
    env.server.move_price(TICKER, 94.0)

    with pytest.raises(OrderExecutionError, match="nicht unter dem aktuellen Kurs"):
        env.executor.execute(decision(Action.SELL, 1, price=94.0))

    # The sell went through, the remaining 2 shares are unprotected and the
    # persistent lock blocks every further order until manual review.
    assert env.server.positions[TICKER]["quantity"] == pytest.approx(2)
    assert env.server.stops() == []
    assert env.state_path.exists()
    with pytest.raises(OrderExecutionError, match="gesperrt"):
        env.executor.execute(decision(Action.BUY, 1, ticker="MSFT_US_EQ", price=400.0))


# ----------------------------------------------------------------------
# Daily limit, kill switch, confirmation
# ----------------------------------------------------------------------

def test_daily_limit_blocks_buy_before_any_write_and_without_lock(env):
    env.executor.execute(decision(Action.BUY, 8))  # 800 of 1000

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        env.executor.execute(decision(Action.BUY, 1, ticker="MSFT_US_EQ", price=400.0))
    assert len(env.server.writes) == 2
    assert not env.state_path.exists()


def test_daily_limit_also_blocks_an_exit_sell(env):
    """A full exit is a market sell and consumes budget like a buy."""
    env.executor.execute(decision(Action.BUY, 9))  # 900 of 1000

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        env.executor.execute(decision(Action.SELL, 9))
    # Position and its stop stay as they were.
    assert env.server.positions[TICKER]["quantity"] == 9
    assert len(env.server.stops()) == 1
    assert not env.state_path.exists()


def test_stop_loss_does_not_consume_daily_budget(env):
    env.executor.execute(decision(Action.BUY, 10))  # exactly 1000

    assert env.guard.used_notional(TODAY) == pytest.approx(DAILY_LIMIT)
    assert len(env.server.stops()) == 1


def test_kill_switch_blocks_buy_and_sell(env):
    env.executor.execute(decision(Action.BUY, 1))
    (env.tmp_path / "STOP_TRADING").write_text("")

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        env.executor.execute(decision(Action.SELL, 1))
    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        env.executor.execute(decision(Action.BUY, 1, ticker="MSFT_US_EQ", price=400.0))
    assert len(env.server.writes) == 2
    # The existing stop-loss stays in place.
    assert len(env.server.stops()) == 1


def test_missing_confirmation_blocks_first_order(env):
    (env.tmp_path / "live_confirmation.json").unlink()

    with pytest.raises(OrderGuardError, match="Go-Live-Bestätigung"):
        env.executor.execute(decision(Action.BUY, 1))
    assert env.server.writes == []
    assert not env.state_path.exists()


def test_live_confirmation_does_not_cover_demo_mismatch(env):
    path = env.tmp_path / "live_confirmation.json"
    path.write_text(
        json.dumps(build_confirmation("live", current_limits_snapshot(DAILY_LIMIT), TODAY))
    )

    with pytest.raises(OrderGuardError, match="Kontomodus"):
        env.executor.execute(decision(Action.BUY, 1))
    assert env.server.writes == []


def test_buy_without_reference_price_is_blocked(env):
    bad = TradingDecision(
        ticker=TICKER,
        action=Action.BUY,
        confidence=0.9,
        reason="test",
        current_price=0.0,
        quantity=1,
    )
    with pytest.raises(OrderGuardError, match="Ordervolumen unbekannt"):
        env.executor.execute(bad)
    assert env.server.writes == []


def test_dry_run_executor_sends_nothing_even_with_enabled_client(env):
    dry = OrderExecutor(
        env.client,
        dry_run=True,
        state_path=env.tmp_path / "dry_state.json",
        order_guard=env.guard,
    )
    result = dry.execute(decision(Action.BUY, 1))

    assert result["status"] == "NOT_SUBMITTED"
    assert env.server.writes == []
