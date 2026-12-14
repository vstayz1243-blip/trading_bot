import ast
from pathlib import Path

import pytest

from backtesting.limit_analysis import LimitDesign, runs_to_complete

SIX = {name: 1 / 6 for name in "ABCDEF"}
EMPTY = {name: 0.0 for name in SIX}


def test_current_limits_need_two_runs_for_todays_cash_depot():
    # 4940.92 EUR cash, six targets of ~823 EUR, orders capped at 500.
    result = runs_to_complete(EMPTY, 4940.92, SIX, LimitDesign(500.0, 1000.0))

    assert result.runs_needed == 2
    first, second = result.runs
    assert first.limited_orders == 6 and first.executed == pytest.approx(3000.0)
    assert second.limited_orders == 0
    assert sum(result.final_values.values()) == pytest.approx(4940.92)
    assert result.final_cash == pytest.approx(0.0, abs=1e-6)


def test_position_cap_below_target_never_completes():
    # 10,000 EUR: each target is ~1667 EUR, above the 1000 EUR position cap.
    result = runs_to_complete(EMPTY, 10_000.0, SIX, LimitDesign(500.0, 1000.0))

    assert result.runs_needed is None
    assert "never completes" in result.reason
    assert all(value <= 1000.0 + 1e-9 for value in result.final_values.values())


def test_percent_limits_scale_with_the_depot():
    design = LimitDesign(max_order_pct=0.20, max_position_over_target=0.05)
    for cash in (4940.92, 10_000.0, 50_000.0):
        assert runs_to_complete(EMPTY, cash, SIX, design).runs_needed == 1


def test_fixed_ceiling_wins_over_percent_cap():
    design = LimitDesign(2500.0, 5000.0, max_order_pct=0.20, max_position_over_target=0.05)
    assert design.order_cap(50_000.0) == 2500.0
    assert design.position_cap(10_000.0, 1 / 6) == pytest.approx(2166.67, abs=0.01)
    assert runs_to_complete(EMPTY, 25_000.0, SIX, design).runs_needed == 2
    assert runs_to_complete(EMPTY, 50_000.0, SIX, design).runs_needed is None


def test_sales_are_capped_and_balanced_portfolio_needs_no_run():
    weights = {"A": 0.5, "B": 0.5}
    assert runs_to_complete({"A": 500.0, "B": 500.0}, 0.0, weights, LimitDesign(100.0)).runs_needed == 0

    # A is 70 %: sell 2000 in steps of 500; the freed cash buys B.
    result = runs_to_complete({"A": 7000.0, "B": 3000.0}, 0.0, weights, LimitDesign(500.0))
    assert result.runs_needed == 4
    assert result.final_values["A"] == pytest.approx(5000.0)
    assert result.final_values["B"] == pytest.approx(5000.0)


def test_slippage_reduces_the_value_bought():
    result = runs_to_complete(
        {"A": 0.0}, 1000.0, {"A": 1.0}, LimitDesign(), slippage_rate=0.001
    )
    assert result.runs_needed == 1
    assert result.final_values["A"] == pytest.approx(1000.0 / 1.001)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_order_value": 0}, {"max_order_pct": 1.5}, {"max_position_value": float("nan")}],
)
def test_invalid_designs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        LimitDesign(**kwargs)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        runs_to_complete({"X": 1.0}, 0.0, {"A": 1.0}, LimitDesign())
    with pytest.raises(ValueError):
        runs_to_complete({"A": 0.0}, -1.0, {"A": 1.0}, LimitDesign())
    with pytest.raises(ValueError):
        runs_to_complete({"A": 0.0}, 0.0, {"A": 1.0}, LimitDesign())


def test_helper_is_pure_and_not_used_by_execution_paths():
    tree = ast.parse(Path("backtesting/limit_analysis.py").read_text())
    modules = {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert modules <= {"__future__", "collections", "dataclasses", "math"}

    for path in [Path("main.py"), *Path("bot").glob("*.py"), *Path("execution").glob("*.py")]:
        assert "limit_analysis" not in path.read_text(), path
