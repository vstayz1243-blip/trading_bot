import pytest


@pytest.fixture(autouse=True)
def _no_real_notifications(monkeypatch):
    """Tests never show a real macOS notification.

    ``MacNotifier`` without an injected runner would call ``osascript``; the
    default runner is replaced here, tests that check the notifier inject
    their own.
    """
    import bot.run_guard as run_guard

    original = run_guard.MacNotifier.__init__

    def init(self, runner=None, which=None, platform=None):
        original(
            self,
            runner=runner or (lambda *args, **kwargs: None),
            which=which or run_guard.shutil.which,
            platform=platform,
        )

    monkeypatch.setattr(run_guard.MacNotifier, "__init__", init)


def make_confirmed_order_guard(tmp_path, account_mode="demo", **kwargs):
    """A real ``OrderGuard`` whose files all live under ``tmp_path``.

    It carries a valid go-live confirmation for ``account_mode`` and the
    current limits, no kill switch and an empty daily journal, so tests of
    other execution checks can reach the (always mocked) broker client. The
    repository's own STOP_TRADING / live_confirmation.json are never touched,
    and the process environment is not consulted.
    """
    from datetime import date

    from execution.live_confirmation import (
        build_confirmation,
        current_limits_snapshot,
        write_confirmation,
    )
    from execution.order_guards import OrderGuard

    guard_dir = tmp_path / "order_guard"
    guard_dir.mkdir(parents=True, exist_ok=True)
    today = kwargs.pop("today", date(2026, 12, 14))
    limit = kwargs.pop("daily_notional_limit", 1000.0)
    confirmation_path = guard_dir / "live_confirmation.json"
    write_confirmation(
        confirmation_path,
        build_confirmation(account_mode, current_limits_snapshot(limit), today),
    )
    return OrderGuard(
        kill_switch_path=guard_dir / "STOP_TRADING",
        confirmation_path=confirmation_path,
        journal_dir=guard_dir / "daily_notional",
        daily_notional_limit=limit,
        environ=kwargs.pop("environ", {}),
        today=lambda: today,
        **kwargs,
    )


@pytest.fixture
def confirmed_order_guard(tmp_path):
    return make_confirmed_order_guard(tmp_path)


@pytest.fixture
def order_guard_factory(tmp_path):
    """Build further ``make_confirmed_order_guard`` variants in ``tmp_path``."""
    return lambda **kwargs: make_confirmed_order_guard(tmp_path, **kwargs)
