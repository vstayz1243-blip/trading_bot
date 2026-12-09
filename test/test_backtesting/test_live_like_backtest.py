import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtesting.benchmark import run_buy_and_hold
from backtesting.cli import (
    _backtest_config,
    build_optimize_parser,
    build_parser,
    build_walk_forward_parser,
)
from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig, Trade
from backtesting.optimization import ParameterGrid
from backtesting.reporting import load_backtest_report, save_backtest_report
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot
from backtesting.walk_forward import WalkForwardConfig, build_windows, run_walk_forward
from config.risk_limits import RISK_LIMITS

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
NO_COSTS = {"fee_rate": 0.0, "slippage_rate": 0.0}


def bar(index, open_, high, low, close):
    return OHLCVBar(
        timestamp=START + timedelta(days=index),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=1_000.0,
    )


def flat_bars(count, price=100.0):
    return [bar(i, price, price, price, price) for i in range(count)]


def patch_signals(monkeypatch, bars, signals):
    index = pd.DatetimeIndex([b.timestamp for b in bars])
    indicators = pd.DataFrame(
        {"sma_fast": 1.0, "sma_slow": 1.0, "rsi": 50.0},
        index=index,
    )
    signal_series = pd.Series(signals, index=index)
    monkeypatch.setattr(
        "backtesting.engine.calculate_indicator_series",
        lambda bars, config: indicators,
    )
    monkeypatch.setattr(
        "backtesting.engine.SMARsiStrategy.generate_signals",
        lambda self, indicators: signal_series,
    )


# --- configuration --------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_order_value": 0},
        {"max_order_value": -1.0},
        {"max_order_value": float("inf")},
        {"max_position_value": True},
        {"stop_loss_pct": 0},
        {"stop_loss_pct": 1},
        {"stop_loss_pct": float("nan")},
    ],
)
def test_backtest_config_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        BacktestConfig(**kwargs)


def test_entry_notional_is_the_tighter_limit():
    assert BacktestConfig().max_entry_notional is None
    assert BacktestConfig(max_order_value=500.0).max_entry_notional == 500.0
    assert BacktestConfig(
        max_order_value=500.0,
        max_position_value=300.0,
    ).max_entry_notional == 300.0


def test_trade_rejects_unknown_exit_reason():
    with pytest.raises(ValueError, match="exit_reason"):
        Trade(
            entry_time=START,
            exit_time=START,
            entry_price=1.0,
            exit_price=1.0,
            quantity=1.0,
            entry_fee=0.0,
            exit_fee=0.0,
            pnl=0.0,
            return_pct=0.0,
            exit_reason="margin_call",
        )


# --- position sizing ------------------------------------------------------


def test_order_value_limit_caps_entry_and_keeps_rest_in_cash(monkeypatch):
    bars = flat_bars(2) + [bar(2, 110.0, 110.0, 110.0, 110.0)]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD", "HOLD"])
    config = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.001,
        slippage_rate=0.0,
        max_order_value=500.0,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    position = result.open_position
    assert position.quantity * position.entry_price == pytest.approx(500.0)
    assert position.entry_fee == pytest.approx(0.5)
    # Cash keeps 9,499.50; the position gains 10% before exit costs.
    assert result.equity_curve[1] == pytest.approx(9_499.5 + 500.0 * 0.999)
    assert result.final_capital == pytest.approx(9_499.5 + 550.0 * 0.999)


def test_limits_above_capital_do_not_change_results(monkeypatch):
    bars = flat_bars(2) + [bar(2, 110.0, 110.0, 110.0, 110.0)]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD", "SELL"])

    unlimited = BacktestEngine(backtest_config=BacktestConfig()).run(bars)
    limited = BacktestEngine(
        backtest_config=BacktestConfig(max_order_value=1e9)
    ).run(bars)

    assert limited == unlimited


# --- stop-loss ------------------------------------------------------------


def test_stop_loss_fills_at_stop_price_when_low_reaches_it(monkeypatch):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 101.0, 99.0, 100.0),  # entry at 100, stop 95
        bar(2, 98.0, 99.0, 94.0, 96.0),  # low touches the stop
        bar(3, 96.0, 97.0, 95.5, 96.0),
    ]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD", "HOLD", "HOLD"])
    config = BacktestConfig(
        initial_capital=1_000.0,
        fee_rate=0.0,
        slippage_rate=0.001,
        stop_loss_pct=0.05,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    (trade,) = result.trades
    entry = 100.0 * 1.001
    assert trade.exit_reason == "stop_loss"
    assert trade.exit_time == bars[2].timestamp
    assert trade.exit_price == pytest.approx(entry * 0.95 * 0.999)
    assert result.open_position is None
    assert result.equity_curve[2] == result.equity_curve[3]


def test_stop_loss_fills_at_open_after_a_gap(monkeypatch):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 100.0, 100.0, 100.0),
        bar(2, 90.0, 91.0, 89.0, 90.0),  # opens below the 95 stop
    ]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD", "HOLD"])
    config = BacktestConfig(**NO_COSTS, stop_loss_pct=0.05)

    result = BacktestEngine(backtest_config=config).run(bars)

    (trade,) = result.trades
    assert trade.exit_reason == "stop_loss"
    assert trade.exit_price == pytest.approx(90.0)


def test_stop_loss_protects_position_on_its_entry_bar(monkeypatch):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 100.0, 80.0, 85.0),  # entry at the open, then a crash
    ]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD"])
    config = BacktestConfig(**NO_COSTS, stop_loss_pct=0.1)

    result = BacktestEngine(backtest_config=config).run(bars)

    (trade,) = result.trades
    assert trade.entry_time == trade.exit_time == bars[1].timestamp
    assert trade.exit_price == pytest.approx(90.0)


def test_no_stop_without_setting_and_signal_exits_are_marked(monkeypatch):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 100.0, 50.0, 60.0),
        bar(2, 60.0, 60.0, 60.0, 60.0),
    ]
    patch_signals(monkeypatch, bars, ["BUY", "SELL", "HOLD"])

    result = BacktestEngine(backtest_config=BacktestConfig(**NO_COSTS)).run(bars)

    (trade,) = result.trades
    assert trade.exit_reason == "signal"
    assert trade.exit_price == pytest.approx(60.0)


def test_strategy_can_reenter_after_a_stop(monkeypatch):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 100.0, 90.0, 92.0),  # stopped out at 95
        bar(2, 92.0, 92.0, 92.0, 92.0),
        bar(3, 92.0, 93.0, 92.0, 93.0),  # re-entry
    ]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD", "BUY", "HOLD"])
    config = BacktestConfig(**NO_COSTS, stop_loss_pct=0.05)

    result = BacktestEngine(backtest_config=config).run(bars)

    assert [t.exit_reason for t in result.trades] == ["stop_loss"]
    assert result.open_position is not None
    assert result.open_position.entry_time == bars[3].timestamp


# --- benchmark, reports, CLI ---------------------------------------------


def test_buy_and_hold_respects_limits_but_ignores_stop_loss():
    bars = flat_bars(1) + [bar(1, 100.0, 100.0, 50.0, 50.0)]
    config = BacktestConfig(
        initial_capital=10_000.0,
        **NO_COSTS,
        max_order_value=1_000.0,
        stop_loss_pct=0.05,
    )

    result = run_buy_and_hold(bars, config)

    assert result.open_position.quantity == pytest.approx(10.0)
    assert result.final_capital == pytest.approx(9_000.0 + 500.0)


def test_backtest_report_records_limits_and_exit_reasons(monkeypatch, tmp_path):
    bars = [
        bar(0, 100.0, 100.0, 100.0, 100.0),
        bar(1, 100.0, 100.0, 90.0, 92.0),
    ]
    patch_signals(monkeypatch, bars, ["BUY", "HOLD"])
    config = BacktestConfig(max_order_value=500.0, stop_loss_pct=0.05)
    result = BacktestEngine(backtest_config=config).run(bars)
    snapshot = HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="TEST",
            interval="1d",
            source="local-fixture",
            captured_at=START,
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )

    path = save_backtest_report(
        tmp_path / "report.json",
        snapshot=snapshot,
        result=result,
        strategy_config=StrategyConfig(),
        backtest_config=config,
    )

    report = load_backtest_report(path)
    assert report["backtest_config"]["max_order_value"] == 500.0
    assert report["backtest_config"]["max_position_value"] is None
    assert report["backtest_config"]["stop_loss_pct"] == 0.05
    assert report["result"]["trades"][0]["exit_reason"] == "stop_loss"
    json.loads(path.read_text(encoding="utf-8"))


REQUIRED = ["--snapshot", "s.json", "--report", "r.json"]


@pytest.mark.parametrize(
    "build",
    [build_parser, build_optimize_parser, build_walk_forward_parser],
)
def test_cli_parsers_accept_explicit_limits(build):
    args = build().parse_args(
        REQUIRED
        + ["--max-order-value", "250", "--stop-loss-pct", "0.05"]
    )

    config = _backtest_config(args)

    assert config.max_order_value == 250.0
    assert config.max_position_value is None
    assert config.stop_loss_pct == 0.05


def test_cli_defaults_keep_all_in_behaviour():
    config = _backtest_config(build_parser().parse_args(REQUIRED))

    assert config.max_entry_notional is None
    assert config.stop_loss_pct is None


def test_cli_live_risk_limits_fill_missing_values_only():
    args = build_parser().parse_args(
        REQUIRED + ["--live-risk-limits", "--max-order-value", "100"]
    )

    config = _backtest_config(args)

    assert config.max_order_value == 100.0
    assert config.max_position_value == RISK_LIMITS.max_position_value


def test_walk_forward_applies_limits_in_every_window():
    import math

    bars = []
    for i in range(400):
        close = 100.0 + i * 0.5 + 4.0 * math.sin(i / 1.5)
        open_ = close - 0.3 * math.cos(i / 1.5)
        bars.append(bar(i, open_, max(open_, close) + 0.5,
                        min(open_, close) - 0.5, close))
    grid = ParameterGrid(
        sma_fast_periods=(3, 5),
        sma_slow_periods=(10, 20),
        rsi_periods=(5, 7),
        rsi_entry_levels=(30.0, 40.0),
        rsi_exit_levels=(60.0,),
    )
    config = BacktestConfig(max_order_value=500.0, stop_loss_pct=0.02)
    wf_config = WalkForwardConfig(train_bars=120, test_bars=60)

    result = run_walk_forward(bars, grid, config, wf_config)

    traded = [w for w in result.windows if w.test_result and w.test_result.trades]
    assert traded
    carried = None
    for window, bounds in zip(result.windows, build_windows(len(bars), wf_config)):
        if window.test_result is None:
            carried = None
            continue
        expected = BacktestEngine(
            window.best_config,
            BacktestConfig(
                initial_capital=window.starting_capital,
                max_order_value=500.0,
                stop_loss_pct=0.02,
            ),
        ).run(
            bars[bounds.train_start:bounds.test_end],
            warmup_bars=bounds.test_start - bounds.train_start,
            initial_position=carried,
        )
        assert window.test_result == expected
        carried = expected.open_position
        for trade in window.test_result.trades:
            assert trade.quantity * trade.entry_price <= 500.0 + 1e-6
