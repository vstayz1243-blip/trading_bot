import ast
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backtesting.cli import _holdings, build_signals_parser, format_signals, main, run_signals_cli
from backtesting.models import BacktestConfig, OHLCVBar, TrendStrategyConfig
from backtesting.portfolio import PortfolioConfig, run_portfolio_backtest
from backtesting.reporting import (
    BacktestReportError,
    load_report,
    load_signal_report,
    save_signal_report,
    strategy_config_from_report,
)
from backtesting.signals import STALE_AFTER_DAYS, build_signal_report
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)

START = datetime(2020, 1, 1, tzinfo=timezone.utc)
TREND = TrendStrategyConfig(10, 40)


def bars_from(closes):
    return tuple(
        OHLCVBar(
            timestamp=START + timedelta(days=i),
            open=close * (1.0 - 0.002 * math.cos(i)),
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000.0,
        )
        for i, close in enumerate(closes)
    )


def wave(count=300, drift=0.15, phase=0.0, level=100.0):
    return bars_from(
        [level + i * drift + 25.0 * math.sin(i / 40.0 + phase) for i in range(count)]
    )


ASSETS = {"A": wave(), "B": wave(drift=0.3, phase=2.5, level=80.0)}
NOW = ASSETS["A"][-1].timestamp + timedelta(days=1)


def snapshot(ticker, bars):
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=bars,
    )


@pytest.mark.parametrize("cut", [120, 150, 180, 210, 240, 270])
def test_report_predicts_the_backtests_next_position(cut):
    history = {asset: bars[:cut] for asset, bars in ASSETS.items()}
    with_next_bar = {asset: bars[: cut + 1] for asset, bars in ASSETS.items()}

    report = build_signal_report(history, TREND, now=NOW)
    backtest = run_portfolio_backtest(
        with_next_bar, TREND, PortfolioConfig(rebalance_bars=None, warmup_bars=40)
    )

    assert report.as_of == history["A"][-1].timestamp
    for signal in report.signals:
        held_after_next_open = backtest.strategy.final_quantities[signal.asset] > 0
        assert signal.invested == held_after_next_open


def test_state_since_and_indicators_describe_the_last_bar():
    report = build_signal_report(ASSETS, TREND, now=NOW)

    for signal in report.signals:
        bars = ASSETS[signal.asset]
        closes = [bar.close for bar in bars]
        assert signal.last_close == closes[-1]
        assert signal.indicators["sma_fast"] == pytest.approx(sum(closes[-10:]) / 10)
        assert signal.indicators["sma_slow"] == pytest.approx(sum(closes[-40:]) / 40)
        assert signal.invested == (
            signal.indicators["sma_fast"] > signal.indicators["sma_slow"]
        )
        assert signal.target_weight == (0.5 if signal.invested else 0.0)
        assert signal.state_since is not None and signal.state_since <= report.as_of
    assert report.invested_weight == sum(s.target_weight for s in report.signals)
    assert not report.stale and report.misaligned_assets == ()


def test_stale_and_misaligned_data_are_flagged():
    shorter = {"A": ASSETS["A"], "B": ASSETS["B"][:-3]}

    report = build_signal_report(
        shorter, TREND, now=NOW + timedelta(days=STALE_AFTER_DAYS + 1)
    )

    assert report.stale
    assert report.misaligned_assets == ("A",)
    assert report.as_of == ASSETS["B"][-4].timestamp


def test_orders_reach_targets_sells_first():
    report = build_signal_report(ASSETS, TREND, now=NOW)
    invested = [s.asset for s in report.signals if s.invested]
    out = [s.asset for s in report.signals if not s.invested]
    assert invested and out, "fixture should have one asset in and one out"
    held_out, held_in = out[0], invested[0]
    close = {s.asset: s.last_close for s in report.signals}

    estimate = build_signal_report(
        ASSETS,
        TREND,
        holdings={held_out: 10.0, held_in: 1.0},
        cash=2_000.0,
        now=NOW,
    )

    equity = 2_000.0 + 10.0 * close[held_out] + close[held_in]
    assert estimate.equity == pytest.approx(equity)
    sides = [(order.side, order.asset, order.reason) for order in estimate.orders]
    assert sides[0] == ("SELL", held_out, "exit")
    buy = estimate.orders[1]
    assert (buy.side, buy.asset, buy.reason) == ("BUY", held_in, "rebalance")
    assert buy.estimated_notional == pytest.approx(0.5 * equity - close[held_in])
    assert buy.quantity == pytest.approx(buy.estimated_notional / close[held_in])


def test_orders_respect_tolerance_and_limits():
    report = build_signal_report(ASSETS, TREND, now=NOW)
    asset = next(s for s in report.signals if s.invested)
    near_target = 0.5 * 10_000.0 / asset.last_close * 0.99
    other = next(s.asset for s in report.signals if s.asset != asset.asset)
    holdings = {asset.asset: near_target, other: 0.0}
    cash = 10_000.0 - near_target * asset.last_close

    loose = build_signal_report(
        ASSETS,
        TREND,
        PortfolioConfig(rebalance_tolerance=0.02),
        holdings=holdings,
        cash=cash,
        now=NOW,
    )
    assert all(order.asset != asset.asset for order in loose.orders)

    capped = build_signal_report(
        ASSETS,
        TREND,
        backtest_config=BacktestConfig(max_position_value=1_000.0, max_order_value=300.0),
        holdings={asset.asset: 0.0},
        cash=10_000.0,
        now=NOW,
    )
    (entry,) = [o for o in capped.orders if o.asset == asset.asset]
    assert entry.reason == "entry" and entry.estimated_notional == pytest.approx(300.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"holdings": {"A": 1.0}}, "together"),
        ({"holdings": {"Z": 1.0}, "cash": 0.0}, "outside"),
        ({"holdings": {"A": -1.0}, "cash": 0.0}, "non-negative"),
        ({"holdings": {}, "cash": -5.0}, "cash"),
    ],
)
def test_invalid_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_signal_report(ASSETS, TREND, now=NOW, **kwargs)


def test_too_little_history_is_rejected():
    with pytest.raises(ValueError, match="Not enough"):
        build_signal_report({"A": wave(30)}, TREND, now=NOW)


def test_signal_report_round_trip_and_tampering(tmp_path):
    snapshots = {name: snapshot(name, bars) for name, bars in ASSETS.items()}
    report = build_signal_report(ASSETS, TREND, holdings={}, cash=1_000.0, now=NOW)

    path = save_signal_report(
        tmp_path / "signals.json",
        snapshots=snapshots,
        report=report,
        strategy_config=TREND,
        portfolio_config=PortfolioConfig(),
        backtest_config=BacktestConfig(),
    )
    loaded = load_signal_report(path)

    assert loaded["orders_submitted"] is False
    assert loaded["as_of"] == report.as_of.isoformat()
    assert len(loaded["estimated_orders"]) == len(report.orders)
    assert [s["invested"] for s in loaded["signals"]] == [s.invested for s in report.signals]
    assert strategy_config_from_report(load_report(path)) == TREND

    document = json.loads(path.read_text())
    document["signals"][0]["invested"] = not document["signals"][0]["invested"]
    path.write_text(json.dumps(document))
    with pytest.raises(BacktestReportError, match="checksum"):
        load_signal_report(path)


def test_signals_cli_prints_a_read_only_report(tmp_path, capsys):
    paths = [
        save_json_snapshot(snapshot("a", ASSETS["A"]), tmp_path / "a.json"),
        save_json_snapshot(snapshot("B", ASSETS["B"]), tmp_path / "b.json"),
    ]
    snapshots_arg = ",".join(str(p) for p in paths)
    args = build_signals_parser().parse_args(
        [
            "--snapshots",
            snapshots_arg,
            "--trend-fast-period",
            "10",
            "--trend-slow-period",
            "40",
            "--cash",
            "1000",
            "--report",
            str(tmp_path / "signals.json"),
        ]
    )

    path, report = run_signals_cli(args)

    assert args.strategy == "sma_crossover"
    assert report.equity == 1_000.0
    assert all(order.side == "BUY" and order.reason == "entry" for order in report.orders)
    assert load_signal_report(path)["orders_submitted"] is False
    text = format_signals(report)
    assert "NOT submitted" in text and "Read-only report" in text

    assert main(["signals", "--snapshots", snapshots_arg,
                 "--trend-fast-period", "10", "--trend-slow-period", "40"]) == 0
    output = capsys.readouterr().out
    assert "Signals as of" in output and "Estimated orders" not in output

    assert main(["signals", "--snapshots", snapshots_arg, "--trend-fast-period", "10",
                 "--trend-slow-period", "40", "--cash", "1000",
                 "--stop-loss-pct", "0.05"]) == 0
    assert "stop ~" in capsys.readouterr().out


def test_holdings_option_parses_ticker_pairs():
    assert _holdings("spy=3, TLT=10.5") == {"SPY": 3.0, "TLT": 10.5}
    for bad in ("SPY", "SPY=x", "=3"):
        with pytest.raises(Exception):
            _holdings(bad)


def test_signal_module_never_imports_broker_or_execution_code():
    source = Path("backtesting/signals.py").read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    for module in imported:
        root = module.split(".")[0]
        assert root in {"__future__", "math", "collections", "dataclasses", "datetime", "backtesting"}
        assert module.split(".")[0] not in {"bot", "execution", "trading212", "client", "config"}


def test_state_since_is_marked_as_lower_bound_when_history_is_short():
    rising = bars_from([100.0 + i for i in range(60)])

    (signal,) = build_signal_report({"A": rising}, TREND, now=NOW).signals

    # Invested since the first bar with a defined slow SMA (index 39).
    assert signal.invested
    assert signal.state_since == rising[39].timestamp
    assert signal.state_since_is_lower_bound

    long = {"A": ASSETS["A"]}
    (full,) = build_signal_report(long, TREND, now=NOW).signals
    assert not full.state_since_is_lower_bound


def test_entries_carry_the_stop_price_with_a_stop_loss():
    config = BacktestConfig(stop_loss_pct=0.05)

    report = build_signal_report(ASSETS, TREND, backtest_config=config,
                                 holdings={}, cash=1_000.0, now=NOW)

    entries = [o for o in report.orders if o.reason == "entry"]
    assert entries
    for order in entries:
        assert order.stop_price == pytest.approx(order.estimated_price * 1.0005 * 0.95)
    plain = build_signal_report(ASSETS, TREND, holdings={}, cash=1_000.0, now=NOW)
    assert all(o.stop_price is None for o in plain.orders)


def test_event_strategy_waits_for_a_new_buy_after_a_stop():
    from backtesting.models import StrategyConfig

    sma_rsi = StrategyConfig(5, 20, 7, 40.0, 80.0)
    # A zig-zag uptrend with a sharp one-day drop every 25 bars: RSI dips
    # below 40 and recovers while the SMA trend stays bullish.
    closes = [100.0]
    for i in range(1, 300):
        closes.append(closes[-1] + (-5.0 if i % 25 == 0 else 1.2 if i % 2 == 0 else -0.6))
    choppy = bars_from(closes)
    # Find a cut where the state is invested but the last signal is not BUY.
    for cut in range(60, 300):
        report = build_signal_report({"A": choppy[:cut]}, sma_rsi, now=NOW)
        (signal,) = report.signals
        if signal.invested and signal.last_signal != "BUY":
            break
    else:
        pytest.fail("fixture has no invested bar without a fresh BUY")

    stopped = build_signal_report({"A": choppy[:cut]}, sma_rsi,
                                  backtest_config=BacktestConfig(stop_loss_pct=0.05),
                                  holdings={}, cash=1_000.0, now=NOW)
    plain = build_signal_report({"A": choppy[:cut]}, sma_rsi,
                                holdings={}, cash=1_000.0, now=NOW)

    assert stopped.orders == () and stopped.awaiting_buy == ("A",)
    assert [o.reason for o in plain.orders] == ["entry"] and plain.awaiting_buy == ()


@pytest.mark.parametrize("cut", [150, 210, 270])
def test_report_with_proxies_predicts_the_backtest(cut):
    proxy = wave(drift=0.2, phase=0.5, level=90.0)
    history = {asset: bars[:cut] for asset, bars in ASSETS.items()}
    with_next = {asset: bars[: cut + 1] for asset, bars in ASSETS.items()}

    report = build_signal_report(history, TREND, now=NOW, signal_bars={"A": proxy})
    backtest = run_portfolio_backtest(
        with_next,
        TREND,
        PortfolioConfig(rebalance_bars=None, warmup_bars=40),
        signal_bars={"A": proxy},
    )

    by_asset = {signal.asset: signal for signal in report.signals}
    assert by_asset["A"].proxied and not by_asset["B"].proxied
    closes = [bar.close for bar in proxy[:cut]]
    assert by_asset["A"].indicators["sma_slow"] == pytest.approx(sum(closes[-40:]) / 40)
    assert by_asset["A"].last_close == ASSETS["A"][cut - 1].close
    for signal in report.signals:
        assert signal.invested == (backtest.strategy.final_quantities[signal.asset] > 0)
