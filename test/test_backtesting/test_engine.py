from datetime import datetime, timedelta, timezone

import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import (
    BacktestConfig,
    OHLCVBar,
    StrategyConfig,
)


def make_bars(closes: list[float]) -> list[OHLCVBar]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=close,
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1000.0,
        )
        for index, close in enumerate(closes)
    ]


def test_engine_returns_initial_capital_without_trades():
    bars = make_bars([100.0] * 60)

    result = BacktestEngine().run(bars)

    assert result.initial_capital == 10_000.0
    assert result.final_capital == pytest.approx(10_000.0)
    assert result.total_trades == 0
    assert result.total_return_pct == pytest.approx(0.0)


def test_engine_requires_historical_bars():
    with pytest.raises(ValueError, match="At least one"):
        BacktestEngine().run([])


def test_equity_curve_contains_one_value_per_bar():
    bars = make_bars([100.0 + index for index in range(60)])

    result = BacktestEngine().run(bars)

    assert len(result.equity_curve) == len(bars)


def test_engine_respects_custom_initial_capital():
    bars = make_bars([100.0] * 60)

    config = BacktestConfig(initial_capital=5_000.0)
    result = BacktestEngine(backtest_config=config).run(bars)

    assert result.initial_capital == 5_000.0
    assert result.final_capital == pytest.approx(5_000.0)


def test_engine_rejects_unsorted_timestamps():
    bars = make_bars([100.0, 101.0, 102.0])
    bars[2] = OHLCVBar(
        timestamp=bars[1].timestamp - timedelta(days=1),
        open=102.0,
        high=103.0,
        low=101.0,
        close=102.0,
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        BacktestEngine().run(bars)
