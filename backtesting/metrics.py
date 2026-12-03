from __future__ import annotations

import math
from collections.abc import Sequence

from backtesting.models import Trade


def _validate_equity_curve(equity_curve: Sequence[float]) -> None:
    for value in equity_curve:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Equity values must be finite and non-negative.")


def calculate_total_return(
    initial_capital: float,
    final_capital: float,
) -> float:
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive.")

    if not math.isfinite(final_capital) or final_capital < 0:
        raise ValueError("final_capital must be finite and non-negative.")

    return (final_capital / initial_capital - 1.0) * 100.0


def calculate_max_drawdown(equity_curve: Sequence[float]) -> float:
    _validate_equity_curve(equity_curve)

    if not equity_curve:
        return 0.0

    peak = equity_curve[0]
    max_drawdown = 0.0

    for equity in equity_curve:
        peak = max(peak, equity)
        if peak > 0:
            drawdown = (peak - equity) / peak
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown * 100.0


def calculate_sharpe_ratio(
    equity_curve: Sequence[float],
    periods_per_year: int = 252,
) -> float:
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year < 1
    ):
        raise ValueError("periods_per_year must be a positive integer.")

    _validate_equity_curve(equity_curve)

    if len(equity_curve) < 3:
        return 0.0

    returns = [
        current / previous - 1.0
        for previous, current in zip(equity_curve, equity_curve[1:])
        if previous > 0
    ]

    if len(returns) < 2:
        return 0.0

    mean_return = sum(returns) / len(returns)
    variance = sum(
        (value - mean_return) ** 2 for value in returns
    ) / (len(returns) - 1)

    standard_deviation = math.sqrt(variance)

    if math.isclose(standard_deviation, 0.0, abs_tol=1e-12):
        return 0.0

    return (
        mean_return
        / standard_deviation
        * math.sqrt(periods_per_year)
    )


def calculate_win_rate(trades: Sequence[Trade]) -> float:
    if not trades:
        return 0.0

    winning_trades = sum(trade.pnl > 0 for trade in trades)
    return winning_trades / len(trades) * 100.0
