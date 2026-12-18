import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


# Repository root; the default location of the local safety files below.
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    """Runtime settings; order execution safety is intentionally locked."""

    credentials_path: str = "credentials.json"
    default_interval: int = 300
    default_ticker: str = "AAPL_US_EQ"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout: float = 300.0
    ollama_max_concurrent: int = 1

    dry_run: Literal[True] = True
    demo_orders_enabled: Literal[False] = False

    # Additional go-live safeguards (see execution/order_guards.py). They
    # only ever block orders; none of them can enable order execution.
    kill_switch_path: str = str(REPO_ROOT / "STOP_TRADING")
    live_confirmation_path: str = str(REPO_ROOT / "live_confirmation.json")
    daily_notional_journal_dir: str = str(REPO_ROOT / "data" / "daily_notional")
    # One largest rebalancing order (PORTFOLIO_RISK_LIMITS.max_order_value)
    # per day; decided 2026-12-18, see docs/GO_LIVE_CHECKLIST.md section 6.
    daily_notional_limit: float = 2500.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.credentials_path, str)
            or not self.credentials_path.strip()
        ):
            raise ValueError("credentials_path must be a non-empty string.")

        if (
            isinstance(self.default_interval, bool)
            or not isinstance(self.default_interval, int)
            or self.default_interval <= 0
        ):
            raise ValueError("default_interval must be a positive integer.")

        if (
            not isinstance(self.default_ticker, str)
            or not self.default_ticker.strip()
        ):
            raise ValueError("default_ticker must be a non-empty string.")

        if (
            not isinstance(self.ollama_base_url, str)
            or not self.ollama_base_url.strip()
        ):
            raise ValueError("ollama_base_url must be a non-empty string.")

        if (
            not isinstance(self.ollama_model, str)
            or not self.ollama_model.strip()
        ):
            raise ValueError("ollama_model must be a non-empty string.")

        if (
            isinstance(self.ollama_timeout, bool)
            or not isinstance(self.ollama_timeout, (int, float))
            or not math.isfinite(self.ollama_timeout)
            or self.ollama_timeout <= 0
        ):
            raise ValueError("ollama_timeout must be positive and finite.")

        if (
            isinstance(self.ollama_max_concurrent, bool)
            or not isinstance(self.ollama_max_concurrent, int)
            or self.ollama_max_concurrent < 1
        ):
            raise ValueError("ollama_max_concurrent must be a positive integer.")

        for name in (
            "kill_switch_path",
            "live_confirmation_path",
            "daily_notional_journal_dir",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if (
            isinstance(self.daily_notional_limit, bool)
            or not isinstance(self.daily_notional_limit, (int, float))
            or not math.isfinite(self.daily_notional_limit)
            or self.daily_notional_limit <= 0
        ):
            raise ValueError("daily_notional_limit must be positive and finite.")

        if self.dry_run is not True:
            raise ValueError("dry_run is locked to True.")

        if self.demo_orders_enabled is not False:
            raise ValueError("demo_orders_enabled is locked to False.")


SETTINGS = RuntimeSettings()
