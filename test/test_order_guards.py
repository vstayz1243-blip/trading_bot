"""Additional go-live guards: kill switch, confirmation, daily notional limit.

Every test uses fakes; no request ever leaves the process. The guards only
ever block: each blocking test asserts that the fake broker recorded zero
order calls.
"""

import ast
import json
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest

from config.settings import SETTINGS, RuntimeSettings
from execution.live_confirmation import (
    build_confirmation,
    current_limits_snapshot,
    expected_phrase,
    load_and_validate,
    main as confirmation_main,
)
from execution.order_executor import DEMO_BASE_URL, OrderExecutor
from execution.order_guards import (
    KILL_SWITCH_ENV,
    OrderGuardError,
    classify_broker_write,
    guard_order_submission,
)
from strategy.decision import Action, TradingDecision


REPO_ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 14)


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------

class RecordingBroker:
    """Fake Trading-212 client that records every order call."""

    base_url = DEMO_BASE_URL
    demo_orders_enabled = True

    def __init__(self, positions=None, orders=None):
        self.broker_calls = []
        self._positions = positions if positions is not None else []
        self._orders = orders if orders is not None else []

    def get_positions(self):
        return list(self._positions)

    def get_pending_orders(self):
        return list(self._orders)

    def place_market_order(self, **kwargs):
        self.broker_calls.append(("place_market_order", kwargs))
        return {"id": 1}

    def place_stop_order(self, **kwargs):
        self.broker_calls.append(("place_stop_order", kwargs))
        return {"id": 2}

    def cancel_order(self, order_id):
        self.broker_calls.append(("cancel_order", order_id))
        return None


def decision(
    action=Action.BUY,
    quantity=2.0,
    price=100.0,
    currency="EUR",
    fx_rate_to_eur=None,
):
    return TradingDecision(
        ticker="AAPL_US_EQ",
        action=action,
        confidence=0.9,
        reason="Testentscheidung",
        current_price=price,
        quantity=quantity,
        price_currency=currency,
        fx_rate_to_eur=fx_rate_to_eur,
    )


def make_executor(tmp_path, guard, broker=None, dry_run=False):
    broker = broker or RecordingBroker()
    executor = OrderExecutor(
        broker,
        dry_run=dry_run,
        position_wait_attempts=1,
        position_wait_interval=0,
        state_path=tmp_path / "order_execution_state.json",
        order_guard=guard,
    )
    return executor, broker


def sell_broker():
    """Position of 2 shares protected by one active stop order."""
    return RecordingBroker(
        positions=[
            {
                "ticker": "AAPL_US_EQ",
                "quantity": 2.0,
                "averagePrice": 100.0,
                "currentPrice": 100.0,
            }
        ],
        orders=[
            {
                "id": 7,
                "ticker": "AAPL_US_EQ",
                "type": "STOP",
                "status": "CONFIRMED",
                "quantity": -2.0,
                "stopPrice": 95.0,
            }
        ],
    )


@pytest.fixture
def guard(order_guard_factory):
    return order_guard_factory(today=TODAY)


def write_journal(guard, total):
    guard.journal_dir.mkdir(parents=True, exist_ok=True)
    guard.journal_path(TODAY).write_text(
        json.dumps(
            {"date": TODAY.isoformat(), "total_notional": total, "orders": []}
        ),
        encoding="utf-8",
    )


# ----------------------------------------------------------------------
# Control: with all guards satisfied the fake broker is reached
# ----------------------------------------------------------------------

def test_control_valid_guards_reach_the_fake_broker(tmp_path, guard):
    executor, broker = make_executor(tmp_path, guard)

    # The fake position never appears, so the executor stops after the buy;
    # what matters here is that the guards let the market order through.
    with pytest.raises(Exception):
        executor.execute(decision())

    assert [name for name, _ in broker.broker_calls] == ["place_market_order"]
    assert broker.broker_calls[0][1]["reference_price"] == 100.0


# ----------------------------------------------------------------------
# DRY_RUN stays the first and absolute block
# ----------------------------------------------------------------------

def test_settings_keep_dry_run_locked():
    assert SETTINGS.dry_run is True
    assert SETTINGS.demo_orders_enabled is False
    with pytest.raises(ValueError, match="dry_run"):
        RuntimeSettings(dry_run=False)


@pytest.mark.parametrize("action", [Action.BUY, Action.SELL])
def test_dry_run_blocks_before_any_guard_or_broker_call(tmp_path, action):
    guard = Mock()
    broker = sell_broker()
    executor, broker = make_executor(tmp_path, guard, broker, dry_run=True)

    result = executor.execute(decision(action))

    assert result["status"] == "NOT_SUBMITTED"
    assert broker.broker_calls == []
    guard.check.assert_not_called()


def test_default_executor_from_settings_is_dry_run(tmp_path):
    broker = RecordingBroker()
    executor = OrderExecutor(broker, dry_run=SETTINGS.dry_run)

    assert executor.execute(decision())["status"] == "NOT_SUBMITTED"
    assert broker.broker_calls == []


# ----------------------------------------------------------------------
# 1. Kill switch
# ----------------------------------------------------------------------

@pytest.mark.parametrize("action", [Action.BUY, Action.SELL])
def test_kill_switch_file_blocks_every_order(tmp_path, guard, action):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    executor, broker = make_executor(tmp_path, guard, sell_broker())

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        executor.execute(decision(action))

    assert broker.broker_calls == []
    # Blocked before the persistent execution lock is set.
    assert not executor.state_path.exists()


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_kill_switch_env_blocks_every_order(tmp_path, order_guard_factory, value):
    guard = order_guard_factory(today=TODAY, environ={KILL_SWITCH_ENV: value})
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        executor.execute(decision())

    assert broker.broker_calls == []


@pytest.mark.parametrize("value", ["", "0"])
def test_kill_switch_env_unset_values_do_not_block(order_guard_factory, value):
    guard = order_guard_factory(today=TODAY, environ={KILL_SWITCH_ENV: value})
    guard.check_kill_switch()


def test_kill_switch_check_error_fails_closed(tmp_path, guard, monkeypatch):
    import execution.order_guards as order_guards

    def broken_lstat(path):
        raise PermissionError("no access")

    monkeypatch.setattr(order_guards.os, "lstat", broken_lstat)
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError):
        executor.execute(decision())

    assert broker.broker_calls == []


@pytest.mark.parametrize("via_env", [False, True])
def test_kill_switch_lets_protective_stop_loss_through(
    tmp_path, order_guard_factory, via_env
):
    """A kill switch set between the buy and its stop-loss must not leave
    the position unprotected."""
    environ = {KILL_SWITCH_ENV: "1"} if via_env else {}
    guard = order_guard_factory(today=TODAY, environ=environ)
    if not via_env:
        guard.kill_switch_path.write_text("", encoding="utf-8")
    executor, broker = make_executor(tmp_path, guard)
    executor._update_pending_stage = Mock()

    # The fake broker never lists the new stop, so verification fails
    # afterwards; what matters is that the stop order reached the broker.
    with pytest.raises(Exception) as excinfo:
        executor._place_and_verify_stop(
            "AAPL_US_EQ",
            {
                "ticker": "AAPL_US_EQ",
                "quantity": 2.0,
                "averagePrice": 100.0,
                "currentPrice": 100.0,
            },
        )

    assert not isinstance(excinfo.value, OrderGuardError)
    assert [name for name, _ in broker.broker_calls] == ["place_stop_order"]
    assert broker.broker_calls[0][1]["quantity"] == -2.0


def test_kill_switch_after_buy_still_places_stop_loss(tmp_path, guard):
    """Kill switch appears between the market buy and the stop-loss."""
    position = {
        "ticker": "AAPL_US_EQ",
        "quantity": 2.0,
        "averagePrice": 100.0,
        "currentPrice": 100.0,
    }
    broker = RecordingBroker()
    executor, broker = make_executor(tmp_path, guard, broker)
    original_market_order = broker.place_market_order

    def buy_then_stop(**kwargs):
        result = original_market_order(**kwargs)
        broker._positions = [position]
        guard.kill_switch_path.write_text("", encoding="utf-8")
        return result

    broker.place_market_order = buy_then_stop

    with pytest.raises(Exception) as excinfo:
        executor.execute(decision())

    assert not isinstance(excinfo.value, OrderGuardError)
    assert [name for name, _ in broker.broker_calls] == [
        "place_market_order",
        "place_stop_order",
    ]


def test_kill_switch_still_blocks_buy_and_cancel_at_guard(guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")

    for kind in ("market_buy", "market_sell", "order", "cancel"):
        with pytest.raises(OrderGuardError, match="Kill-Switch"):
            guard.check(
                kind=kind,
                ticker="AAPL_US_EQ",
                quantity=1.0,
                notional=10.0,
                account_mode="demo",
                reserve=False,
                currency="EUR",
            )

    guard.check(
        kind="stop_loss",
        ticker="AAPL_US_EQ",
        quantity=-1.0,
        notional=None,
        account_mode="demo",
        reserve=False,
    )


def test_kill_switch_stop_loss_unreadable_switch_still_allowed(
    guard, monkeypatch
):
    import execution.order_guards as order_guards

    original_lstat = order_guards.os.lstat

    def lstat(path):
        if Path(path) == guard.kill_switch_path:
            raise PermissionError("no access")
        return original_lstat(path)

    monkeypatch.setattr(order_guards.os, "lstat", lstat)

    guard.check(
        kind="stop_loss",
        ticker="AAPL_US_EQ",
        quantity=-1.0,
        notional=None,
        account_mode="demo",
        reserve=False,
    )
    with pytest.raises(PermissionError):
        guard.check(
            kind="market_buy",
            ticker="AAPL_US_EQ",
            quantity=1.0,
            notional=10.0,
            account_mode="demo",
            reserve=False,
            currency="EUR",
        )


def test_kill_switch_appearing_mid_execution_blocks_broker_call(
    tmp_path, guard
):
    """The guard is re-checked immediately before the broker call."""
    executor, broker = make_executor(tmp_path, guard, sell_broker())
    original_mark_pending = executor._mark_pending

    def mark_pending_then_stop(**kwargs):
        original_mark_pending(**kwargs)
        guard.kill_switch_path.write_text("", encoding="utf-8")

    executor._mark_pending = mark_pending_then_stop

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        executor.execute(decision(Action.SELL))

    # Neither the stop cancellation nor the market sell was sent; the
    # persistent lock stays set (fail closed).
    assert broker.broker_calls == []
    assert executor.state_path.exists()


# ----------------------------------------------------------------------
# 2. Go-live confirmation
# ----------------------------------------------------------------------

def _rewrite_confirmation(guard, **changes):
    record = json.loads(guard.confirmation_path.read_text(encoding="utf-8"))
    record.update(changes)
    guard.confirmation_path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda g: g.confirmation_path.unlink(), id="missing"),
        pytest.param(
            lambda g: g.confirmation_path.write_text("{oops", encoding="utf-8"),
            id="malformed-json",
        ),
        pytest.param(
            lambda g: g.confirmation_path.write_text("[]", encoding="utf-8"),
            id="not-an-object",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, account_mode="live"),
            id="other-account-mode",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, phrase="ja"),
            id="wrong-phrase",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, confirmed_on="2099-01-01"),
            id="future-date",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, confirmed_on="gestern"),
            id="invalid-date",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(
                g,
                limits={
                    **current_limits_snapshot(1000.0),
                    "max_order_value": 999999.0,
                },
            ),
            id="limits-differ",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, limits={}),
            id="limits-missing",
        ),
        pytest.param(
            lambda g: _rewrite_confirmation(g, version=2),
            id="unknown-version",
        ),
    ],
)
def test_invalid_confirmation_blocks_orders(tmp_path, guard, mutate):
    mutate(guard)
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError):
        executor.execute(decision())

    assert broker.broker_calls == []


def test_confirmation_is_bound_to_the_daily_limit(tmp_path, guard):
    """Raising the daily limit invalidates an existing confirmation."""
    guard.daily_notional_limit = 5000.0
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Limits"):
        executor.execute(decision())

    assert broker.broker_calls == []


def test_live_account_requires_live_confirmation(tmp_path, guard):
    broker = RecordingBroker()
    broker.base_url = "https://live.trading212.com/api/v0"

    # The existing demo-only check already blocks; the guard would as well.
    executor, broker = make_executor(tmp_path, guard, broker)
    with pytest.raises(Exception):
        executor.execute(decision())
    assert broker.broker_calls == []

    with pytest.raises(OrderGuardError, match="live"):
        guard_order_submission(
            guard,
            kind="market_buy",
            ticker="AAPL_US_EQ",
            quantity=1.0,
            notional=10.0,
            account_mode="live",
            reserve=False,
        )


# ----------------------------------------------------------------------
# 3. Daily notional limit
# ----------------------------------------------------------------------

def test_daily_limit_blocks_order_exceeding_remaining_budget(tmp_path, guard):
    write_journal(guard, 900.0)
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        executor.execute(decision(quantity=2.0, price=100.0))

    assert broker.broker_calls == []


def test_daily_limit_blocks_single_order_above_limit(tmp_path, guard):
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        executor.execute(decision(quantity=11.0, price=100.0))

    assert broker.broker_calls == []


def test_daily_limit_blocks_sells_too(tmp_path, guard):
    write_journal(guard, 950.0)
    executor, broker = make_executor(tmp_path, guard, sell_broker())

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        executor.execute(decision(Action.SELL, quantity=2.0, price=100.0))

    assert broker.broker_calls == []


@pytest.mark.parametrize(
    "content",
    [
        "{kaputt",
        "[]",
        json.dumps({"date": "2026-12-13", "total_notional": 0, "orders": []}),
        json.dumps({"date": "2026-12-14", "total_notional": -1, "orders": []}),
        json.dumps({"date": "2026-12-14", "total_notional": "0", "orders": []}),
        json.dumps({"date": "2026-12-14", "total_notional": 0}),
    ],
)
def test_unreadable_daily_journal_fails_closed(tmp_path, guard, content):
    guard.journal_dir.mkdir(parents=True, exist_ok=True)
    guard.journal_path(TODAY).write_text(content, encoding="utf-8")
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Tagesjournal"):
        executor.execute(decision())

    assert broker.broker_calls == []


def test_journal_that_is_a_directory_fails_closed(tmp_path, guard):
    guard.journal_path(TODAY).mkdir(parents=True)
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError):
        executor.execute(decision())

    assert broker.broker_calls == []


def test_usd_order_is_converted_to_eur_for_the_daily_limit(tmp_path, guard):
    # 6 x 100 USD = 600 USD; at 1.25 EUR/USD that is 750 EUR. With 300 EUR
    # already used the EUR total (1050) exceeds the limit, the USD total
    # (900) would not.
    write_journal(guard, 300.0)
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        executor.execute(
            decision(quantity=6.0, price=100.0, currency="USD", fx_rate_to_eur=1.25)
        )

    assert broker.broker_calls == []


def test_usd_order_within_eur_limit_reaches_broker(tmp_path, guard):
    # 15 x 100 USD = 1500 USD exceeds 1000 in USD, but at 0.6 EUR/USD it is
    # only 900 EUR.
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(Exception):
        executor.execute(
            decision(quantity=15.0, price=100.0, currency="USD", fx_rate_to_eur=0.6)
        )

    assert [name for name, _ in broker.broker_calls] == ["place_market_order"]
    kwargs = broker.broker_calls[0][1]
    assert kwargs["price_currency"] == "USD"
    assert kwargs["fx_rate_to_eur"] == 0.6


@pytest.mark.parametrize("currency", ["USD", None])
def test_order_without_fx_rate_is_blocked(tmp_path, guard, currency):
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Wechselkurs|Währung"):
        executor.execute(decision(quantity=1.0, price=10.0, currency=currency))

    assert broker.broker_calls == []
    assert not executor.state_path.exists()


def test_notional_in_account_currency():
    from execution.order_guards import OrderGuard

    convert = OrderGuard.notional_in_account_currency
    assert convert(100.0, "EUR", None) == 100.0
    assert convert(100.0, "eur", 5.0) == 100.0  # EUR ignores any rate
    assert convert(100.0, "USD", 0.9) == pytest.approx(90.0)
    for currency, rate in (
        ("USD", None),
        ("USD", -1.0),
        ("USD", True),
        ("USD", float("inf")),
        ("", 1.0),
        ("EURO", 1.0),
        (None, 1.0),
    ):
        with pytest.raises(OrderGuardError):
            convert(100.0, currency, rate)


def test_unknown_notional_blocks_order(tmp_path, guard):
    executor, broker = make_executor(tmp_path, guard)

    with pytest.raises(OrderGuardError, match="Ordervolumen"):
        executor.execute(decision(price=0.0))

    assert broker.broker_calls == []


def test_reservation_accumulates_per_day(tmp_path, guard):
    for _ in range(2):
        guard.check(
            kind="market_buy",
            ticker="AAPL_US_EQ",
            quantity=4.0,
            notional=400.0,
            account_mode="demo",
            reserve=True,
            currency="EUR",
        )

    assert guard.used_notional(TODAY) == 800.0
    with pytest.raises(OrderGuardError, match="Tageslimit"):
        guard.check(
            kind="market_buy",
            ticker="AAPL_US_EQ",
            quantity=3.0,
            notional=300.0,
            account_mode="demo",
            reserve=True,
            currency="EUR",
        )
    assert guard.used_notional(TODAY) == 800.0

    # A new day starts with a fresh budget in a new journal file.
    guard.today = lambda: date(2026, 12, 15)
    assert guard.used_notional() == 0.0


def test_check_only_does_not_reserve(tmp_path, guard):
    guard.check(
        kind="market_buy",
        ticker="AAPL_US_EQ",
        quantity=1.0,
        notional=500.0,
        account_mode="demo",
        reserve=False,
        currency="EUR",
    )
    assert not guard.journal_path(TODAY).exists()


def test_guard_errors_are_wrapped_and_block():
    broken = Mock()
    broken.check.side_effect = ZeroDivisionError("bug")

    with pytest.raises(OrderGuardError):
        guard_order_submission(
            broken,
            kind="market_buy",
            ticker="X",
            quantity=1.0,
            notional=1.0,
            account_mode="demo",
            reserve=True,
            currency="EUR",
        )

    with pytest.raises(OrderGuardError):
        guard_order_submission(
            None,
            kind="market_buy",
            ticker="X",
            quantity=1.0,
            notional=1.0,
            account_mode="demo",
            reserve=True,
            currency="EUR",
        )


def test_settings_default_daily_limit_and_paths():
    assert SETTINGS.daily_notional_limit == 1000.0
    assert Path(SETTINGS.kill_switch_path) == REPO_ROOT / "STOP_TRADING"
    assert Path(SETTINGS.live_confirmation_path) == (
        REPO_ROOT / "live_confirmation.json"
    )
    for value in (0, -1, float("inf"), True):
        with pytest.raises(ValueError):
            RuntimeSettings(daily_notional_limit=value)


@pytest.mark.parametrize(
    ("method", "endpoint", "payload", "expected"),
    [
        ("DELETE", "/equity/orders/42", None, "cancel"),
        ("DELETE", "/equity/orders/abc", None, "order"),
        ("POST", "/equity/orders/stop", {"quantity": -1.0}, "stop_loss"),
        ("POST", "/equity/orders/stop", {"quantity": 1.0}, "order"),
        ("POST", "/equity/orders/stop", {}, "order"),
        ("POST", "/equity/orders/market", {"quantity": -1.0}, "order"),
        ("POST", "/equity/orders/limit", {"quantity": 1.0}, "order"),
        ("PUT", "/equity/orders/42", None, "order"),
        ("POST", "https://live.trading212.com/api/v0/equity/orders/stop",
         {"quantity": -1.0}, "order"),
    ],
)
def test_classify_broker_write(method, endpoint, payload, expected):
    assert classify_broker_write(method, endpoint, payload) == expected


# ----------------------------------------------------------------------
# Client level: guard immediately before the HTTP request
# ----------------------------------------------------------------------

def make_http_client(guard):
    from client.trading212 import Trading212Client

    client = Trading212Client.__new__(Trading212Client)
    client.base_url = DEMO_BASE_URL
    client.max_retries = 0
    client.demo_orders_enabled = True
    client.order_guard = guard
    client.session = Mock()
    response = Mock(status_code=200, ok=True, content=b'{"id": 5}')
    response.json.return_value = {"id": 5}
    client.session.request.return_value = response
    return client


def test_client_kill_switch_blocks_every_risk_increasing_write(tmp_path, guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    client = make_http_client(guard)

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.place_market_order(
            "AAPL_US_EQ", 1.0, reference_price=100.0, price_currency="EUR"
        )
    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.place_market_order(
            "AAPL_US_EQ", -1.0, reference_price=100.0, price_currency="EUR"
        )
    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.cancel_order(42)
    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.post(
            "/equity/orders/limit",
            json={"quantity": 1},
            notional=1.0,
            notional_currency="EUR",
        )
    # A buying stop order is no protective stop-loss.
    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.post("/equity/orders/stop", json={"quantity": 1.0})

    client.session.request.assert_not_called()


def test_client_kill_switch_lets_protective_stop_loss_through(tmp_path, guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    client = make_http_client(guard)

    client.place_stop_order("AAPL_US_EQ", -1.0, 95.0)

    assert client.session.request.call_count == 1
    assert client.session.request.call_args.kwargs["url"].endswith(
        "/equity/orders/stop"
    )
    # The stop-loss does not consume the daily budget.
    assert guard.used_notional(TODAY) == 0.0


def test_client_kill_switch_stop_loss_still_needs_confirmation(tmp_path, guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    guard.confirmation_path.unlink()
    client = make_http_client(guard)

    with pytest.raises(OrderGuardError):
        client.place_stop_order("AAPL_US_EQ", -1.0, 95.0)

    client.session.request.assert_not_called()


def test_client_usd_order_is_reserved_in_eur(tmp_path, guard):
    client = make_http_client(guard)

    # 10 x 100 USD at 0.9 EUR/USD = 900 EUR (1000 in USD would fit too,
    # 1000 EUR would not); the journal counts EUR.
    client.place_market_order(
        "AAPL_US_EQ",
        10.0,
        reference_price=100.0,
        price_currency="USD",
        fx_rate_to_eur=0.9,
    )
    assert guard.used_notional(TODAY) == pytest.approx(900.0)
    journal = json.loads(guard.journal_path(TODAY).read_text(encoding="utf-8"))
    entry = journal["orders"][0]
    assert entry["currency"] == "EUR"
    assert entry["notional"] == pytest.approx(900.0)
    assert entry["instrument_currency"] == "USD"
    assert entry["instrument_notional"] == 1000.0
    assert entry["fx_rate_to_eur"] == 0.9


@pytest.mark.parametrize(
    "currency, fx_rate",
    [
        ("USD", None),
        ("USD", 0.0),
        ("USD", float("nan")),
        (None, None),
        (None, 1.0),
        ("UNKNOWN", 1.0),
    ],
)
def test_client_order_without_eur_conversion_is_blocked(
    tmp_path, guard, currency, fx_rate
):
    client = make_http_client(guard)

    with pytest.raises(OrderGuardError, match="Wechselkurs|Währung"):
        client.place_market_order(
            "AAPL_US_EQ",
            1.0,
            reference_price=10.0,
            price_currency=currency,
            fx_rate_to_eur=fx_rate,
        )

    client.session.request.assert_not_called()
    assert not guard.journal_path(TODAY).exists()


def test_client_reads_are_not_blocked_by_kill_switch(tmp_path, guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    client = make_http_client(guard)
    client.session.request.return_value.json.return_value = []

    assert client.get_pending_orders() == []


def test_client_market_order_without_reference_price_is_blocked(tmp_path, guard):
    client = make_http_client(guard)

    with pytest.raises(OrderGuardError, match="Ordervolumen"):
        client.place_market_order("AAPL_US_EQ", 1.0)
    with pytest.raises(OrderGuardError, match="Ordervolumen"):
        client.post("/equity/orders/market", json={"quantity": 1.0})

    client.session.request.assert_not_called()


def test_client_missing_confirmation_blocks(tmp_path, guard):
    guard.confirmation_path.unlink()
    client = make_http_client(guard)

    with pytest.raises(OrderGuardError):
        client.place_market_order(
            "AAPL_US_EQ", 1.0, reference_price=10.0, price_currency="EUR"
        )

    client.session.request.assert_not_called()


def test_client_without_guard_is_blocked(tmp_path):
    client = make_http_client(None)

    with pytest.raises(OrderGuardError):
        client.cancel_order(42)

    client.session.request.assert_not_called()


def test_client_reserves_notional_before_sending(tmp_path, guard):
    client = make_http_client(guard)

    client.place_market_order(
        "AAPL_US_EQ", 6.0, reference_price=100.0, price_currency="EUR"
    )
    assert guard.used_notional(TODAY) == 600.0

    with pytest.raises(OrderGuardError, match="Tageslimit"):
        client.place_market_order(
            "AAPL_US_EQ", -5.0, reference_price=100.0, price_currency="EUR"
        )

    assert client.session.request.call_count == 1

    # A protective stop-loss sell does not consume the budget.
    client.place_stop_order("AAPL_US_EQ", -6.0, 95.0)
    assert client.session.request.call_count == 2
    assert guard.used_notional(TODAY) == 600.0


def test_client_demo_lock_still_blocks_first(tmp_path, guard):
    client = make_http_client(guard)
    client.demo_orders_enabled = False

    with pytest.raises(RuntimeError, match="Demo-Orderausführung"):
        client.place_market_order(
            "AAPL_US_EQ", 1.0, reference_price=10.0, price_currency="EUR"
        )

    client.session.request.assert_not_called()
    assert not guard.journal_path(TODAY).exists()


# ----------------------------------------------------------------------
# Legacy trading212 package (can target the live API)
# ----------------------------------------------------------------------

def make_legacy_client(guard, base_url="https://live.trading212.com/api/v0"):
    from trading212.client import Trading212Client as LegacyClient

    client = LegacyClient.__new__(LegacyClient)
    client.base_url = base_url
    client.order_guard = guard
    client.session = Mock()
    return client


def test_legacy_client_market_orders_are_always_blocked(tmp_path, guard):
    from trading212.orders import Trading212Orders

    client = make_legacy_client(guard, base_url=DEMO_BASE_URL)
    orders = Trading212Orders(client)

    with pytest.raises(OrderGuardError):
        orders.market_order("AAPL_US_EQ", 1.0)
    with pytest.raises(OrderGuardError):
        orders.limit_order("AAPL_US_EQ", 1.0, 10.0)

    client.session.post.assert_not_called()


def test_legacy_live_client_requires_live_confirmation(tmp_path, guard):
    from trading212.orders import Trading212Orders

    orders = Trading212Orders(make_legacy_client(guard))

    with pytest.raises(OrderGuardError, match="live"):
        orders.cancel(42)
    with pytest.raises(OrderGuardError, match="live"):
        orders.stop_order("AAPL_US_EQ", -1.0, 95.0)

    orders.client.session.delete.assert_not_called()
    orders.client.session.post.assert_not_called()


def test_legacy_client_kill_switch_and_missing_guard_block(tmp_path, guard):
    guard.kill_switch_path.write_text("", encoding="utf-8")
    client = make_legacy_client(guard, base_url=DEMO_BASE_URL)

    with pytest.raises(OrderGuardError, match="Kill-Switch"):
        client.delete("/equity/orders/42")

    unguarded = make_legacy_client(None, base_url=DEMO_BASE_URL)
    with pytest.raises(OrderGuardError):
        unguarded.post("/equity/orders/stop", json={"quantity": -1.0})

    client.session.delete.assert_not_called()
    unguarded.session.post.assert_not_called()


# ----------------------------------------------------------------------
# Go-live confirmation CLI (never writes into the repository here)
# ----------------------------------------------------------------------

def run_cli(tmp_path, typed, interactive=True, mode="demo"):
    path = tmp_path / "confirmation" / "live_confirmation.json"
    lines = []
    code = confirmation_main(
        ["--account-mode", mode, "--path", str(path)],
        input_fn=lambda prompt: typed,
        output=lines.append,
        is_interactive=lambda: interactive,
        today=TODAY,
    )
    return code, path, lines


def test_cli_wrong_phrase_writes_nothing(tmp_path):
    code, path, _ = run_cli(tmp_path, "ja")
    assert code == 1
    assert not path.exists()


def test_cli_requires_interactive_terminal(tmp_path):
    code, path, _ = run_cli(tmp_path, expected_phrase("demo"), interactive=False)
    assert code == 2
    assert not path.exists()


def test_cli_exact_phrase_creates_valid_confirmation(tmp_path):
    code, path, lines = run_cli(tmp_path, expected_phrase("live"), mode="live")

    assert code == 0
    record = load_and_validate(path, "live", current_limits_snapshot(), TODAY)
    assert record["account_mode"] == "live"
    assert record["confirmed_on"] == TODAY.isoformat()
    assert record["limits"] == current_limits_snapshot()
    assert any("DRY_RUN" in line for line in lines)

    # A second run never overwrites the existing confirmation.
    code, _, _ = run_cli(tmp_path, expected_phrase("live"), mode="live")
    assert code == 1


def test_build_confirmation_rejects_unknown_mode():
    with pytest.raises(ValueError):
        build_confirmation("paper", current_limits_snapshot(), TODAY)


def test_repository_contains_no_confirmation_or_kill_switch_file():
    """The confirmation is created only by Daniel via the CLI."""
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files", "live_confirmation.json", "STOP_TRADING"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert tracked.strip() == ""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "live_confirmation.json" in gitignore
    assert "data/daily_notional/" in gitignore


# ----------------------------------------------------------------------
# Static checks: no order path bypasses the guard function
# ----------------------------------------------------------------------

SOURCE_FILES = [
    path
    for path in REPO_ROOT.rglob("*.py")
    if not {".venv", "venv", "test", ".claude", "build", "dist"}
    & set(path.relative_to(REPO_ROOT).parts)
]

HTTP_WRITE_METHODS = {"post", "delete", "put", "patch", "request"}
BROKER_ORDER_METHODS = {"place_market_order", "place_stop_order", "cancel_order"}
LEGACY_ORDER_METHODS = {
    "market_order",
    "limit_order",
    "stop_order",
    "stop_limit_order",
    "cancel",
    "close",
    "close_position",
}


def _rel(path):
    return path.relative_to(REPO_ROOT).as_posix()


def _functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _calls(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            yield child


def _call_name(call):
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _is_http_write(call):
    """``<...>.session.<post|delete|...>(...)`` or ``requests.<...>(...)``."""
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in HTTP_WRITE_METHODS:
        return False
    owner = func.value
    if isinstance(owner, ast.Name):
        return owner.id in {"requests", "session"}
    if isinstance(owner, ast.Attribute):
        return owner.attr == "session"
    return False


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_static_source_files_were_found():
    names = {_rel(path) for path in SOURCE_FILES}
    assert "client/trading212.py" in names
    assert "execution/order_executor.py" in names
    assert "trading212/client.py" in names


def test_static_only_the_two_clients_import_requests():
    importers = set()
    for path in SOURCE_FILES:
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            if "requests" in names:
                importers.add(_rel(path))

    # bot/run_guard.py imports requests only to classify network
    # exceptions; it makes no HTTP call (checked below and by the
    # HTTP-write check).
    assert importers == {
        "client/trading212.py",
        "trading212/client.py",
        "bot/run_guard.py",
    }
    run_guard = _parse(REPO_ROOT / "bot/run_guard.py")
    for call in _calls(run_guard):
        func = call.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            assert func.value.id != "requests" or func.attr[0].isupper(), (
                ast.unparse(call)
            )


def test_static_broker_endpoints_only_in_client_packages():
    offenders = [
        _rel(path)
        for path in SOURCE_FILES
        if "/equity/orders" in path.read_text(encoding="utf-8")
        and _rel(path).split("/")[0] not in {"client", "trading212"}
        # The guard module only classifies endpoints; it sends nothing.
        and _rel(path) != "execution/order_guards.py"
    ]
    assert offenders == []


def test_static_every_http_write_is_preceded_by_the_guard():
    allowed = {
        ("client/trading212.py", "_request"): "_guard_write",
        ("trading212/client.py", "post"): "_guard_write",
        ("trading212/client.py", "delete"): "_guard_write",
    }
    found = set()

    for path in SOURCE_FILES:
        tree = _parse(path)
        for function in _functions(tree):
            for call in _calls(function):
                if not _is_http_write(call):
                    continue
                key = (_rel(path), function.name)
                assert key in allowed, f"Unguarded HTTP write in {key}"
                guard_lines = [
                    other.lineno
                    for other in _calls(function)
                    if _call_name(other) == allowed[key]
                ]
                assert guard_lines and min(guard_lines) < call.lineno, key
                found.add(key)

    assert found == set(allowed)


def test_static_guard_write_helpers_call_the_guard_function():
    for rel in ("client/trading212.py", "trading212/client.py"):
        tree = _parse(REPO_ROOT / rel)
        helpers = [f for f in _functions(tree) if f.name == "_guard_write"]
        assert len(helpers) == 1, rel
        names = {_call_name(call) for call in _calls(helpers[0])}
        assert "guard_order_submission" in names, rel
        # reserve=True: the client reserves the daily notional.
        reserve = [
            kw.value.value
            for call in _calls(helpers[0])
            if _call_name(call) == "guard_order_submission"
            for kw in call.keywords
            if kw.arg == "reserve"
        ]
        assert reserve == [True], rel


def test_static_client_guard_runs_for_every_non_get_request():
    tree = _parse(REPO_ROOT / "client/trading212.py")
    request = next(f for f in _functions(tree) if f.name == "_request")
    source = ast.unparse(request)
    assert "retryable = method == 'GET'" in source

    guard_ifs = [
        node
        for node in request.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "not retryable"
        and _call_name(node.body[0].value) == "_guard_write"
    ]
    loops = [node for node in request.body if isinstance(node, ast.For)]
    # The guard is a top-level statement of _request (not inside a branch
    # that could be skipped) and runs before the request loop.
    assert len(guard_ifs) == 1 and len(loops) == 1
    assert guard_ifs[0].lineno < loops[0].lineno


def test_static_executor_guards_every_broker_call():
    tree = _parse(REPO_ROOT / "execution/order_executor.py")
    checked = 0

    for function in _functions(tree):
        calls = sorted(_calls(function), key=lambda c: (c.lineno, c.col_offset))
        last_guard = None
        for call in calls:
            name = _call_name(call)
            if name == "_guard_broker_call":
                last_guard = call
            elif name in BROKER_ORDER_METHODS:
                assert last_guard is not None, (
                    f"{function.name}: {name} without preceding guard"
                )
                kind = next(
                    kw.value.value for kw in last_guard.keywords if kw.arg == "kind"
                )
                expected = {
                    "place_market_order": {"market_buy", "market_sell"},
                    "place_stop_order": {"stop_loss"},
                    "cancel_order": {"cancel"},
                }[name]
                assert kind in expected, (function.name, name, kind)
                last_guard = None  # one guard per broker call
                checked += 1

    assert checked == 4

    helper = next(f for f in _functions(tree) if f.name == "_guard_broker_call")
    assert "guard_order_submission" in {_call_name(c) for c in _calls(helper)}


def test_static_no_other_module_calls_broker_order_methods():
    allowed_prefixes = ("client/", "trading212/", "execution/order_executor.py")
    offenders = []

    for path in SOURCE_FILES:
        rel = _rel(path)
        if rel.startswith(allowed_prefixes):
            continue
        for call in _calls(_parse(path)):
            name = _call_name(call)
            if name in BROKER_ORDER_METHODS:
                offenders.append((rel, name, call.lineno))
            elif name in LEGACY_ORDER_METHODS and isinstance(call.func, ast.Attribute):
                owner = ast.unparse(call.func.value)
                if "order" in owner.lower() or "position" in owner.lower():
                    offenders.append((rel, name, call.lineno))

    assert offenders == []


def test_static_executor_dry_run_check_precedes_guards():
    tree = _parse(REPO_ROOT / "execution/order_executor.py")
    execute = next(f for f in _functions(tree) if f.name == "execute")
    names = [
        _call_name(call)
        for call in sorted(_calls(execute), key=lambda c: (c.lineno, c.col_offset))
    ]
    dry_run_line = next(
        node.lineno
        for node in ast.walk(execute)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "self.dry_run"
    )
    first_guard_line = min(
        call.lineno
        for call in _calls(execute)
        if _call_name(call) == "_guard_broker_call"
    )
    assert dry_run_line < first_guard_line
    assert names.index("_require_demo_execution") < names.index(
        "_guard_broker_call"
    )
    assert names.index("_ensure_not_blocked") < names.index("_guard_broker_call")
