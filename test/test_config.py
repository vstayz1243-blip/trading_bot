from dataclasses import FrozenInstanceError

import pytest

from config.risk_limits import RISK_LIMITS, RiskLimits
from config.settings import SETTINGS, RuntimeSettings


def test_default_risk_limits_preserve_existing_values():
    assert RISK_LIMITS.min_confidence == 0.65
    assert RISK_LIMITS.max_order_value == 500.0
    assert RISK_LIMITS.max_position_value == 1000.0
    assert RISK_LIMITS.quantity_precision == 6


def test_risk_limits_are_immutable():
    with pytest.raises(FrozenInstanceError):
        RISK_LIMITS.max_order_value = 1000.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_confidence": -0.1},
        {"min_confidence": 1.1},
        {"max_order_value": 0},
        {"max_order_value": float("inf")},
        {"max_position_value": -1},
        {"quantity_precision": -1},
        {"quantity_precision": True},
    ],
)
def test_invalid_risk_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        RiskLimits(**kwargs)


def test_execution_settings_keep_safe_defaults():
    assert SETTINGS.dry_run is True
    assert SETTINGS.demo_orders_enabled is False


def test_runtime_settings_are_immutable():
    with pytest.raises(FrozenInstanceError):
        SETTINGS.dry_run = False


def test_runtime_settings_reject_live_execution():
    with pytest.raises(ValueError, match="dry_run"):
        RuntimeSettings(dry_run=False)


def test_runtime_settings_reject_demo_orders():
    with pytest.raises(ValueError, match="demo_orders_enabled"):
        RuntimeSettings(demo_orders_enabled=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ollama_base_url": ""},
        {"ollama_model": ""},
        {"ollama_timeout": 0},
        {"ollama_timeout": float("nan")},
        {"ollama_max_concurrent": 0},
        {"ollama_max_concurrent": True},
    ],
)
def test_invalid_runtime_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        RuntimeSettings(**kwargs)


def test_portfolio_risk_limits_defaults_match_the_approved_values():
    from config.risk_limits import PORTFOLIO_RISK_LIMITS

    assert PORTFOLIO_RISK_LIMITS.max_order_pct == 0.20
    assert PORTFOLIO_RISK_LIMITS.max_position_over_target == 0.05
    assert PORTFOLIO_RISK_LIMITS.max_order_value == 2500.0
    assert PORTFOLIO_RISK_LIMITS.max_position_value == 5000.0
    with pytest.raises(FrozenInstanceError):
        PORTFOLIO_RISK_LIMITS.max_order_value = 1e9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_order_pct": 0},
        {"max_order_pct": 1.01},
        {"max_order_pct": float("nan")},
        {"max_position_over_target": -0.05},
        {"max_position_over_target": 2},
        {"max_order_value": 0},
        {"max_order_value": float("inf")},
        {"max_position_value": -1},
        {"max_position_value": True},
        {"quantity_precision": -1},
    ],
)
def test_invalid_portfolio_risk_limits_are_rejected(kwargs):
    from config.risk_limits import PortfolioRiskLimits

    with pytest.raises(ValueError):
        PortfolioRiskLimits(**kwargs)


@pytest.mark.parametrize(
    ("equity", "order_cap", "position_cap"),
    [
        # 20 % of the depot and (1/6 + 5 pp) of it, until the EUR caps bite.
        (5_000.0, 1_000.0, 5_000.0 * (1 / 6 + 0.05)),
        (15_000.0, 2_500.0, 15_000.0 * (1 / 6 + 0.05)),
        (50_000.0, 2_500.0, 5_000.0),
    ],
)
def test_portfolio_caps_scale_with_the_depot_value_up_to_the_eur_caps(
    equity, order_cap, position_cap
):
    from config.risk_limits import PORTFOLIO_RISK_LIMITS

    assert PORTFOLIO_RISK_LIMITS.order_cap(equity) == pytest.approx(order_cap)
    assert PORTFOLIO_RISK_LIMITS.position_cap(equity, 1 / 6) == pytest.approx(position_cap)


@pytest.mark.parametrize("equity", [0.0, -1.0, float("nan"), float("inf"), None, True])
def test_portfolio_caps_are_zero_for_an_unusable_depot_value(equity):
    from config.risk_limits import PORTFOLIO_RISK_LIMITS

    assert PORTFOLIO_RISK_LIMITS.order_cap(equity) == 0.0
    assert PORTFOLIO_RISK_LIMITS.position_cap(equity, 0.2) == 0.0
