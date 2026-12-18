"""Manual kill-switch check: real SETTINGS paths and the real environment.

Shows, for the kill switch as it is set right now (file STOP_TRADING in the
repository root, or TRADING_BOT_STOP), which order kinds the order guard
blocks, and that read requests still go out. (That the client runs the
guard before every write request is covered by the automated tests in
test/test_order_guards.py; this script calls no order method.)

No broker: the HTTP session is a Mock, nothing leaves the machine, and no
credentials are read (the client is built without __init__). Orders are
checked without reserving the daily notional, so no journal is written.

    touch STOP_TRADING && .venv/bin/python -m scripts.manual.check_kill_switch; rm STOP_TRADING
    TRADING_BOT_STOP=1 .venv/bin/python -m scripts.manual.check_kill_switch
"""
import logging
import os
from unittest.mock import Mock

from config.settings import SETTINGS
from client.trading212 import DEMO_BASE_URL, Trading212Client
from execution.order_guards import OrderGuard, OrderGuardError, guard_order_submission

logging.basicConfig(level=logging.WARNING, format="    log: %(message)s")
guard = OrderGuard.from_settings(SETTINGS)
print(f"Datei {SETTINGS.kill_switch_path}: {'vorhanden' if os.path.exists(SETTINGS.kill_switch_path) else 'fehlt'}")
print(f"TRADING_BOT_STOP={os.environ.get('TRADING_BOT_STOP')!r}")
print(f"Kill-Switch aktiv: {guard.kill_switch_active()}")

orders = [
    ("market_buy", 1.0, 100.0),
    ("market_sell", -1.0, 100.0),
    ("order", 1.0, 100.0),
    ("cancel", None, None),
    ("stop_loss", -1.0, None),
]
for kind, qty, notional in orders:
    try:
        guard_order_submission(
            guard, kind=kind, ticker="IUSA_EQ", quantity=qty, notional=notional,
            account_mode="demo", reserve=False, currency="EUR",
        )
        print(f"  {kind:12s} DURCHGELASSEN")
    except OrderGuardError as exc:
        reason = "Kill-Switch" if "Kill-Switch" in str(exc) else str(exc).split(".")[0]
        print(f"  {kind:12s} blockiert: {reason}")

client = Trading212Client.__new__(Trading212Client)
client.base_url = DEMO_BASE_URL
client.max_retries = 0
client.demo_orders_enabled = False
client.order_guard = guard
client.session = Mock()
response = Mock(status_code=200, ok=True, content=b"[]")
response.json.return_value = []
client.session.request.return_value = response

client.get_positions()
print(f"  Lesen (GET positions): ok, Request gesendet: {client.session.request.call_count == 1}")
