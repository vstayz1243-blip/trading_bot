from datetime import datetime, timedelta

import pytest

from backtesting.metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_total_return,
    calculate_win_rate,
)
from backtesting.models import Trade


def create_trade(pnl: float) -> Trade:
    timestamp = datetime(2026, 1, 1)

    return Trade(
        entry_time=timestamp,
        exit_time=timestamp + timedelta(days=1),
        entry_price=100.0,
        exit_price=100.0,
        quantity=1.0,
        entry_fee=0.0,
        exit_fee=0.0,
        pnl=pnl,
        return_pct=pnl,
    )


class TestTotalReturn:
    def test_positive_return(self):
        assert calculate_total_return(10_000, 12_000) == pytest.approx(20.0)

    def test_negative_return(self):
        assert calculate_total_return(10_000, 9_000) == pytest.approx(-10.0)

    def test_no_return(self):
        assert calculate_total_return(10_000, 10_000) == pytest.approx(0.0)


class TestMaxDrawdown:
    def test_calculates_largest_drawdown(self):
        equity = [100.0, 120.0, 90.0, 110.0]

        assert calculate_max_drawdown(equity) == pytest.approx(25.0)

    def test_no_drawdown(self):
        assert calculate_max_drawdown([100.0, 110.0, 120.0]) == 0.0

    def test_empty_equity_curve(self):
        assert calculate_max_drawdown([]) == 0.0


class TestSharpeRatio:
    def test_calculates_annualized_sharpe_ratio(self):
        equity = [100.0, 110.0, 99.0, 118.8]

        result = calculate_sharpe_ratio(equity, periods_per_year=252)

        assert result > 0.0

    def test_returns_zero_for_insufficient_data(self):
        assert calculate_sharpe_ratio([100.0, 110.0]) == 0.0

    def test_returns_zero_for_constant_returns(self):
        equity = [100.0, 110.0, 121.0, 133.1]

        assert calculate_sharpe_ratio(equity) == 0.0

    def test_rejects_invalid_periods_per_year(self):
        with pytest.raises(ValueError):
            calculate_sharpe_ratio([100.0, 110.0, 120.0], 0)


class TestWinRate:
    def test_calculates_win_rate(self):
        trades = [
            create_trade(10.0),
            create_trade(-5.0),
            create_trade(0.0),
        ]

        assert calculate_win_rate(trades) == pytest.approx(100 / 3)

    def test_returns_zero_without_trades(self):
        assert calculate_win_rate([]) == 0.0

    def test_all_trades_profitable(self):
        trades = [create_trade(10.0), create_trade(20.0)]

        assert calculate_win_rate(trades) == 100.0


class TestMetricValidation:
    @pytest.mark.parametrize(
        "initial,final",
        [
            (0.0, 100.0),
            (-100.0, 100.0),
            (float("nan"), 100.0),
            (100.0, float("inf")),
            (100.0, -1.0),
        ],
    )
    def test_total_return_rejects_invalid_capital(self, initial, final):
        with pytest.raises(ValueError):
            calculate_total_return(initial, final)

    @pytest.mark.parametrize(
        "equity",
        [
            [100.0, -10.0, 90.0],
            [100.0, float("nan"), 90.0],
            [100.0, float("inf"), 90.0],
        ],
    )
    def test_max_drawdown_rejects_invalid_equity(self, equity):
        with pytest.raises(ValueError):
            calculate_max_drawdown(equity)

    def test_sharpe_rejects_non_integer_periods(self):
        with pytest.raises(ValueError):
            calculate_sharpe_ratio([100.0, 110.0, 120.0], 252.5)

    def test_sharpe_rejects_invalid_equity(self):
        with pytest.raises(ValueError):
            calculate_sharpe_ratio([100.0, -10.0, 120.0])
