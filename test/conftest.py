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
