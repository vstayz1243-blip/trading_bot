import asyncio
import json
import math
import pickle
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.benchmark import run_buy_and_hold
from backtesting.cli import (
    _weights,
    build_portfolio_parser,
    format_portfolio,
    main,
    run_portfolio_cli,
)
from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig, TrendStrategyConfig
from backtesting.portfolio import (
    PortfolioConfig,
    PortfolioResult,
    align_bars,
    run_portfolio_backtest,
)
from backtesting.reporting import (
    BacktestReportError,
    load_portfolio_report,
    load_report,
    save_portfolio_report,
    strategy_config_from_report,
)
from backtesting.service import BacktestService
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)
from backtesting.strategies import strategy_config_to_dict
from backtesting.task_handler import run_portfolio_backtest_task
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings

START = datetime(2020, 1, 1, tzinfo=timezone.utc)
TREND = TrendStrategyConfig(10, 40)


def bars_from(closes, start=START):
    return tuple(
        OHLCVBar(
            timestamp=start + timedelta(days=i),
            open=close * (1.0 - 0.002 * math.cos(i)),
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000.0,
        )
        for i, close in enumerate(closes)
    )


def wave(count=500, drift=0.15, period=40.0, phase=0.0, level=100.0):
    return bars_from(
        [level + i * drift + 25.0 * math.sin(i / period + phase) for i in range(count)]
    )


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


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_orchestrator(resource_manager=None):
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=resource_manager or AlwaysAvailable(),
    )


# --- configuration and alignment ------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": {}},
        {"weights": {"A": 0.7, "B": 0.4}},
        {"weights": {"A": 0.0}},
        {"weights": {"A": True}},
        {"weights": {"": 0.5}},
        {"rebalance_bars": 0},
        {"rebalance_bars": 2.5},
        {"rebalance_tolerance": 1.0},
        {"rebalance_tolerance": -0.1},
        {"warmup_bars": -1},
    ],
)
def test_portfolio_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        PortfolioConfig(**kwargs)


def test_weights_default_to_equal_and_must_name_the_assets():
    assert PortfolioConfig().target_weights(("A", "B", "C", "D")) == {
        "A": 0.25,
        "B": 0.25,
        "C": 0.25,
        "D": 0.25,
    }
    partial = PortfolioConfig(weights={"A": 0.3, "B": 0.3})
    assert partial.target_weights(("A", "B")) == {"A": 0.3, "B": 0.3}
    with pytest.raises(ValueError, match="exactly"):
        partial.target_weights(("A", "C"))


def test_bars_are_aligned_to_common_timestamps():
    a = wave(10)
    b = tuple(bar for i, bar in enumerate(wave(12)) if i != 4)

    timestamps, aligned = align_bars({"A": a, "B": b})

    assert len(timestamps) == 9
    assert a[4].timestamp not in timestamps
    assert [bar.timestamp for bar in aligned["A"]] == list(timestamps)
    assert [bar.timestamp for bar in aligned["B"]] == list(timestamps)

    with pytest.raises(ValueError, match="duplicate"):
        align_bars({"A": a + (a[-1],)})
    with pytest.raises(ValueError, match="fewer than two"):
        align_bars({"A": a, "B": wave(5, level=50.0)[:1]})
    with pytest.raises(ValueError, match="At least one"):
        align_bars({})


# --- equivalence with the single-asset engine -------------------------------


@pytest.mark.parametrize("cash_rate", [0.0, 0.02])
def test_single_asset_portfolio_matches_engine_and_buy_and_hold(cash_rate):
    bars = wave()
    config = BacktestConfig(cash_rate=cash_rate)

    result = run_portfolio_backtest(
        {"A": bars},
        TREND,
        PortfolioConfig(rebalance_bars=None, warmup_bars=60),
        config,
    )

    engine = BacktestEngine(TREND, config).run(list(bars), warmup_bars=60)
    assert result.strategy.equity_curve == pytest.approx(engine.equity_curve)
    assert len([f for f in result.strategy.fills if f.side == "BUY"]) == (
        engine.total_trades + (engine.open_position is not None)
    )

    # Like the engine, the starting cash earns interest from the last
    # warm-up close to the first trading bar.
    funded = BacktestConfig(
        initial_capital=10_000.0 * config.cash_growth(bars[59].timestamp, bars[60].timestamp),
        cash_rate=cash_rate,
    )
    benchmark = run_buy_and_hold(bars[60:], funded)
    assert result.benchmark.equity_curve == pytest.approx(benchmark.equity_curve)
    assert result.start == bars[60].timestamp and result.bars == len(bars) - 60


def test_warmup_defaults_to_the_strategy_lookback():
    result = run_portfolio_backtest({"A": wave()}, TREND)

    assert result.warmup_bars == TREND.lookback_bars == 40
    with pytest.raises(ValueError, match="warmup_bars"):
        run_portfolio_backtest({"A": wave(50)}, TREND, PortfolioConfig(warmup_bars=49))


# --- portfolio behaviour ----------------------------------------------------


def test_rebalancing_restores_target_weights_without_borrowing():
    assets = {"A": wave(phase=0.0), "B": wave(drift=0.4, phase=2.0, level=80.0)}
    config = PortfolioConfig(rebalance_bars=10, warmup_bars=60)

    result = run_portfolio_backtest(assets, TREND, config)

    benchmark = result.benchmark
    assert all(value <= 1.0 + 1e-9 for value in benchmark.exposure_curve)
    assert min(benchmark.exposure_curve) > 0.99
    rebalances = [f for f in benchmark.fills if f.reason == "rebalance"]
    assert rebalances
    # After a rebalance the two holdings are worth the same.
    day = rebalances[-1].timestamp
    index = next(i for i, bar in enumerate(assets["A"]) if bar.timestamp == day)
    values = [
        benchmark_quantity(benchmark, asset, day) * assets[asset][index].open
        for asset in ("A", "B")
    ]
    assert values[0] == pytest.approx(values[1], rel=0.01)


def benchmark_quantity(run, asset, until):
    quantity = 0.0
    for fill in run.fills:
        if fill.asset == asset and fill.timestamp <= until:
            quantity += fill.quantity if fill.side == "BUY" else -fill.quantity
    return quantity


def test_uninvested_share_stays_in_cash():
    falling = bars_from([300.0 - i * 0.4 for i in range(300)])
    rising = bars_from([100.0 + i * 0.4 for i in range(300)])

    result = run_portfolio_backtest(
        {"DOWN": falling, "UP": rising},
        TREND,
        PortfolioConfig(rebalance_bars=5, warmup_bars=60),
    )

    assert {f.asset for f in result.strategy.fills} == {"UP"}
    # UP is kept at half the equity; DOWN's half is never redistributed.
    assert max(result.strategy.exposure_curve) < 0.52
    assert result.strategy.max_drawdown_pct < result.benchmark.max_drawdown_pct


def test_future_bars_do_not_change_earlier_equity():
    a, b = wave(), wave(drift=0.3, phase=1.0)
    altered_a = a[:300] + tuple(
        OHLCVBar(bar.timestamp, bar.open * 3, bar.high * 3, bar.low * 3, bar.close * 3, 1.0)
        for bar in a[300:]
    )
    config = PortfolioConfig(warmup_bars=60)

    original = run_portfolio_backtest({"A": a, "B": b}, TREND, config)
    changed = run_portfolio_backtest({"A": altered_a, "B": b}, TREND, config)

    # Bar 299 is the last bar before the change (index 239 after warm-up).
    assert original.strategy.equity_curve[:240] == changed.strategy.equity_curve[:240]
    assert original.strategy.equity_curve[240:] != changed.strategy.equity_curve[240:]


def test_position_limit_caps_every_holding():
    assets = {"A": wave(), "B": wave(drift=0.3, phase=1.0)}

    result = run_portfolio_backtest(
        assets,
        TREND,
        PortfolioConfig(warmup_bars=60),
        BacktestConfig(max_position_value=1_000.0),
    )
    for fill in result.strategy.fills:
        if fill.side == "BUY":
            assert fill.quantity * fill.price <= 1_000.0 + 1e-6
    assert max(result.strategy.exposure_curve) < 0.25


def test_sma_rsi_strategy_also_runs_in_a_portfolio():
    choppy = bars_from(
        [100.0 + i * 0.3 + 6.0 * math.sin(i / 1.5) + 15.0 * math.sin(i / 40) for i in range(400)]
    )
    result = run_portfolio_backtest(
        {"A": choppy, "B": wave(drift=0.3, phase=1.0)},
        StrategyConfig(5, 20, 7, 40.0, 60.0),
    )

    assert result.strategy.fills
    assert result.strategy.equity_curve != result.benchmark.equity_curve


# --- task, service, report and CLI ----------------------------------------


def test_task_result_is_pickleable():
    result = run_portfolio_backtest_task(
        assets={"A": wave(), "B": wave(drift=0.3)},
        strategy_config=TREND,
        portfolio_config=PortfolioConfig(warmup_bars=60),
    )

    assert isinstance(result, PortfolioResult)
    assert pickle.loads(pickle.dumps(result)) == result

    with pytest.raises(ValueError, match="assets"):
        run_portfolio_backtest_task(assets={}, strategy_config=TREND)
    with pytest.raises(TypeError, match="portfolio_config"):
        run_portfolio_backtest_task(
            assets={"A": wave()}, strategy_config=TREND, portfolio_config={}
        )


def test_service_runs_portfolio_in_process_pool():
    snapshots = {"A": snapshot("A", wave()), "B": snapshot("B", wave(drift=0.3))}

    async def scenario():
        orchestrator = make_orchestrator()
        service = BacktestService(orchestrator)
        try:
            task = await service.submit_portfolio_snapshots(
                snapshots, TREND, PortfolioConfig(warmup_bars=60)
            )
            assert set(task.metadata["historical_snapshots"]) == {"A", "B"}
            return await service.wait_for_portfolio_result(task.task_id, timeout=60)
        finally:
            await orchestrator.shutdown()

    result = asyncio.run(scenario())

    assert result == run_portfolio_backtest(
        {"A": snapshots["A"].bars, "B": snapshots["B"].bars},
        TREND,
        PortfolioConfig(warmup_bars=60),
    )


def test_portfolio_report_round_trip_and_tampering(tmp_path):
    snapshots = {"A": snapshot("A", wave()), "B": snapshot("B", wave(drift=0.3))}
    config = PortfolioConfig(warmup_bars=60)
    result = run_portfolio_backtest(
        {name: s.bars for name, s in snapshots.items()}, TREND, config
    )

    path = save_portfolio_report(
        tmp_path / "portfolio.json",
        snapshots=snapshots,
        result=result,
        strategy_config=TREND,
        portfolio_config=config,
        backtest_config=BacktestConfig(),
    )
    report = load_portfolio_report(path)

    assert report["strategy_config"] == strategy_config_to_dict(TREND)
    assert report["portfolio_config"]["weights"] == {"A": 0.5, "B": 0.5}
    assert report["strategy"]["fill_count"] == len(result.strategy.fills)
    assert report["benchmark_always_invested"]["equity_curve"] == list(
        result.benchmark.equity_curve
    )
    assert strategy_config_from_report(load_report(path)) == TREND

    document = json.loads(path.read_text())
    document["strategy"]["total_return_pct"] += 1
    path.write_text(json.dumps(document))
    with pytest.raises(BacktestReportError, match="checksum"):
        load_portfolio_report(path)


def test_weights_option_parses_ticker_pairs():
    assert _weights("spy=0.4, TLT=0.3") == {"SPY": 0.4, "TLT": 0.3}
    for bad in ("SPY", "SPY=x", "=0.5"):
        with pytest.raises(Exception):
            _weights(bad)


def test_portfolio_cli_writes_a_verified_report(tmp_path, capsys):
    paths = [
        save_json_snapshot(snapshot("aaa", wave()), tmp_path / "a.json"),
        save_json_snapshot(snapshot("BBB", wave(drift=0.3)), tmp_path / "b.json"),
    ]
    args = build_portfolio_parser().parse_args(
        [
            "--snapshots",
            ",".join(str(p) for p in paths),
            "--report",
            str(tmp_path / "out.json"),
            "--trend-fast-period",
            "10",
            "--trend-slow-period",
            "40",
            "--weights",
            "AAA=0.6,BBB=0.4",
            "--rebalance-bars",
            "0",
            "--cash-rate",
            "0.01",
        ]
    )
    assert args.strategy == "sma_crossover"

    path, result = asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))

    report = load_portfolio_report(path)
    assert report["portfolio_config"] == {
        "weights": {"AAA": 0.6, "BBB": 0.4},
        "rebalance_bars": None,
        "rebalance_tolerance": 0.0,
        "warmup_bars": 40,
        "trailing_stop": False,
        "stop_cooldown_bars": 0,
        "contribution": 0.0,
        "contribution_bars": 21,
        "rebalance_sells": True,
    }
    assert report["always_invested_strategy"] is False
    assert report["backtest_config"]["cash_rate"] == 0.01
    assert result.assets == ("AAA", "BBB")
    assert "always_invested" in format_portfolio(result)

    duplicate = build_portfolio_parser().parse_args(
        ["--snapshots", f"{paths[0]},{paths[0]}", "--report", str(tmp_path / "x.json")]
    )
    with pytest.raises(ValueError, match="Two snapshots"):
        asyncio.run(run_portfolio_cli(duplicate, orchestrator_factory=make_orchestrator))

    with pytest.raises(SystemExit):
        main(
            [
                "portfolio",
                "--snapshots",
                str(paths[0]),
                "--report",
                str(tmp_path / "y.json"),
                "--rebalance-tolerance",
                "1.5",
            ]
        )
    assert "rebalance_tolerance" in capsys.readouterr().err


# --- stop-loss -------------------------------------------------------------


def dipping(count=500):
    """Choppy prices with regular deep intraday dips, so stops trigger."""
    bars = []
    for i in range(count):
        close = 100.0 + i * 0.3 + 6.0 * math.sin(i / 1.5) + 15.0 * math.sin(i / 40)
        open_ = close * (1.0 - 0.004 * math.cos(i * 1.3))
        low = min(open_, close) * (0.94 if i % 9 == 0 else 0.99)
        bars.append(
            OHLCVBar(START + timedelta(days=i), open_, max(open_, close) * 1.012, low, close, 1.0)
        )
    return tuple(bars)


@pytest.mark.parametrize(
    "strategy_config", [TREND, StrategyConfig(5, 20, 7, 40.0, 60.0)]
)
@pytest.mark.parametrize("stop_loss_pct", [0.02, 0.05])
def test_single_asset_stops_match_the_engine(strategy_config, stop_loss_pct):
    bars = dipping()
    config = BacktestConfig(stop_loss_pct=stop_loss_pct)

    result = run_portfolio_backtest(
        {"A": bars},
        strategy_config,
        PortfolioConfig(rebalance_bars=None, warmup_bars=60),
        config,
    )
    engine = BacktestEngine(strategy_config, config).run(list(bars), warmup_bars=60)

    engine_stops = [t for t in engine.trades if t.exit_reason == "stop_loss"]
    portfolio_stops = [f for f in result.strategy.fills if f.reason == "stop_loss"]
    assert engine_stops, "fixture should trigger stops"
    assert [f.timestamp for f in portfolio_stops] == [t.exit_time for t in engine_stops]
    assert [f.price for f in portfolio_stops] == pytest.approx(
        [t.exit_price for t in engine_stops]
    )
    assert result.strategy.equity_curve == pytest.approx(engine.equity_curve)
    assert not [f for f in result.benchmark.fills if f.reason == "stop_loss"]


def test_stops_stay_at_the_entry_fill_through_rebalancing():
    assets = {"A": dipping(), "B": wave(drift=0.3, phase=1.0)}
    result = run_portfolio_backtest(
        assets,
        TREND,
        PortfolioConfig(rebalance_bars=1, warmup_bars=60),
        BacktestConfig(stop_loss_pct=0.03),
    )

    opens = {bar.timestamp: bar.open for bar in assets["A"]}
    entry = None
    checked = 0
    for fill in (f for f in result.strategy.fills if f.asset == "A"):
        if fill.side == "BUY" and fill.reason == "signal":
            entry = fill.price
        elif fill.reason == "stop_loss":
            stop = entry * (1 - 0.03)
            assert fill.price == pytest.approx(min(opens[fill.timestamp], stop) * (1 - 0.0005))
            checked += 1
    assert checked
    assert any(f.reason == "rebalance" and f.asset == "A" for f in result.strategy.fills)


# --- proxy signals ---------------------------------------------------------


def shifted(bars, factor=1.0, skip=()):
    """The same dates with scaled prices, optionally missing some bars."""
    return tuple(
        OHLCVBar(b.timestamp, b.open * factor, b.high * factor, b.low * factor, b.close * factor, 1.0)
        for i, b in enumerate(bars)
        if i not in skip
    )


def test_a_proxy_identical_to_the_asset_gives_the_same_result():
    assets = {"A": wave(), "B": wave(drift=0.3, phase=1.0)}
    config = PortfolioConfig(warmup_bars=60)

    plain = run_portfolio_backtest(assets, TREND, config)
    proxied = run_portfolio_backtest(
        assets, TREND, config, signal_bars={"A": shifted(assets["A"], 2.0)}
    )

    assert proxied.proxied_assets == ("A",)
    assert proxied.strategy.equity_curve == pytest.approx(plain.strategy.equity_curve)
    assert proxied.benchmark == plain.benchmark


def test_proxy_dates_map_to_the_latest_proxy_bar_on_or_before():
    from backtesting.portfolio import invested_states, proxy_signals
    from backtesting.strategies import create_strategy

    strategy = create_strategy(TREND)
    proxy = wave()
    gappy = shifted(proxy, skip=set(range(100, 300, 7)))
    timestamps = [bar.timestamp for bar in proxy]

    mapped = proxy_signals(strategy, gappy, timestamps)

    states = invested_states(
        strategy.generate_signals(strategy.calculate_indicators(list(gappy)))
    )
    dates = [bar.timestamp for bar in gappy]
    for index, timestamp in enumerate(timestamps):
        latest = max(i for i, d in enumerate(dates) if d <= timestamp)
        if mapped[index] != "HOLD":
            assert mapped[index] == ("BUY" if states[latest] else "SELL")
    assert mapped[:39] == ["HOLD"] * 39


def test_proxy_signals_are_causal():
    assets = {"A": wave(), "B": wave(drift=0.3, phase=1.0)}
    proxy = wave(drift=0.2, phase=0.5)
    altered = proxy[:300] + shifted(proxy[300:], 0.5)
    config = PortfolioConfig(warmup_bars=60)

    original = run_portfolio_backtest(assets, TREND, config, signal_bars={"A": proxy})
    changed = run_portfolio_backtest(assets, TREND, config, signal_bars={"A": altered})

    # A proxy change on bar 300 can act at the earliest on bar 301's open.
    assert original.strategy.equity_curve[: 301 - 60] == changed.strategy.equity_curve[: 301 - 60]
    assert original.strategy.equity_curve != changed.strategy.equity_curve
    with pytest.raises(ValueError, match="outside"):
        run_portfolio_backtest(assets, TREND, config, signal_bars={"Z": proxy})


def test_portfolio_cli_records_signal_snapshots(tmp_path):
    a = save_json_snapshot(snapshot("AAA", wave()), tmp_path / "a.json")
    b = save_json_snapshot(snapshot("BBB", wave(drift=0.3)), tmp_path / "b.json")
    proxy = save_json_snapshot(snapshot("PROXY", wave(drift=0.2, phase=0.5)), tmp_path / "p.json")
    args = build_portfolio_parser().parse_args(
        [
            "--snapshots", f"{a},{b}",
            "--report", str(tmp_path / "out.json"),
            "--trend-fast-period", "10", "--trend-slow-period", "40",
            "--signal-snapshots", f"aaa={proxy}",
        ]
    )

    path, result = asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))

    report = load_portfolio_report(path)
    assert result.proxied_assets == ("AAA",)
    assert report["signal_snapshots"]["AAA"]["ticker"] == "PROXY"
    assert "signals from proxies for AAA" in format_portfolio(result)

    args.signal_snapshots = {"ZZZ": proxy}
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))


def test_portfolio_cli_applies_and_records_the_tax_model(tmp_path):
    a = save_json_snapshot(snapshot("AAA", wave()), tmp_path / "a.json")
    b = save_json_snapshot(snapshot("BBB", wave(drift=0.3)), tmp_path / "b.json")
    base = [
        "--snapshots", f"{a},{b}",
        "--trend-fast-period", "10", "--trend-slow-period", "40",
    ]
    args = build_portfolio_parser().parse_args(
        base + [
            "--report", str(tmp_path / "taxed.json"),
            "--tax", "--tax-allowance", "0",
            "--tax-exemption", "0.3", "--tax-exemptions", "bbb=0",
            "--tax-non-funds", "bbb",
        ]
    )

    path, result = asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))

    report = load_portfolio_report(path)
    assert report["tax_config"]["exemptions"] == {"BBB": 0.0}
    assert report["tax_config"]["default_exemption"] == 0.3
    assert report["tax_config"]["vorabpauschale"] is True
    assert report["tax_config"]["non_funds"] == ["BBB"]
    assert report["tax_config"]["base_rates"]["2023"] == 0.0255
    assert report["strategy"]["taxes_paid"] == pytest.approx(result.strategy.taxes_paid)
    assert result.strategy.after_tax_annual_return_pct is not None
    assert "after tax" in format_portfolio(result)

    plain_args = build_portfolio_parser().parse_args(
        base + ["--report", str(tmp_path / "plain.json")]
    )
    _, plain = asyncio.run(run_portfolio_cli(plain_args, orchestrator_factory=make_orchestrator))
    assert load_portfolio_report(tmp_path / "plain.json")["tax_config"] is None
    assert "after tax" not in format_portfolio(plain)

    args.tax_exemptions = {"ZZZ": 0.3}
    with pytest.raises(ValueError, match="unknown"):
        asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))


# --- always invested with a protective stop ------------------------------


def rise_and_drop():
    closes = [100.0 + i * 0.5 for i in range(101)]  # 100 -> 150
    closes += [150.0 - 3.0 * i for i in range(1, 11)]  # down to 120
    closes += [120.0 + i for i in range(1, 41)]  # recovers
    start = datetime(2024, 1, 1)
    return tuple(
        OHLCVBar(start + timedelta(days=i), c, c * 1.002, c * 0.998, c, 1.0)
        for i, c in enumerate(closes)
    )


def test_always_invested_without_stop_equals_its_benchmark():
    from backtesting.portfolio import run_always_invested

    other = tuple(
        OHLCVBar(b.timestamp, b.open * 0.5, b.high * 0.5, b.low * 0.5, b.close * 0.5, 1.0)
        for b in reversed(rise_and_drop())
    )
    other = tuple(
        OHLCVBar(a.timestamp, b.open, b.high, b.low, b.close, 1.0)
        for a, b in zip(rise_and_drop(), other)
    )
    result = run_always_invested({"A": rise_and_drop(), "B": other})

    assert result.strategy == result.benchmark
    assert result.warmup_bars == 0


def test_a_stop_from_entry_never_fires_but_a_trailing_stop_does():
    from backtesting.portfolio import run_always_invested

    assets = {"A": rise_and_drop()}
    stop = BacktestConfig(stop_loss_pct=0.1)

    fixed = run_always_invested(assets, PortfolioConfig(), stop)
    trailing = run_always_invested(assets, PortfolioConfig(trailing_stop=True), stop)

    assert not [f for f in fixed.strategy.fills if f.reason == "stop_loss"]
    exits = [f for f in trailing.strategy.fills if f.reason == "stop_loss"]
    assert len(exits) == 1
    # Highest close 150 -> stop at 135, hit on the way down to 120.
    assert exits[0].price == pytest.approx(135.0 * (1 - 0.0005))
    # Without a cooldown it buys again at the next open.
    entry = next(
        f for f in trailing.strategy.fills
        if f.reason == "signal" and f.timestamp > exits[0].timestamp
    )
    assert entry.timestamp == exits[0].timestamp + timedelta(days=1)


def test_the_cooldown_delays_the_re_entry():
    from backtesting.portfolio import run_always_invested

    result = run_always_invested(
        {"A": rise_and_drop()},
        PortfolioConfig(trailing_stop=True, stop_cooldown_bars=5),
        BacktestConfig(stop_loss_pct=0.1),
    )

    exit_fill = next(f for f in result.strategy.fills if f.reason == "stop_loss")
    entry = next(
        f for f in result.strategy.fills
        if f.reason == "signal" and f.timestamp > exit_fill.timestamp
    )
    assert entry.timestamp == exit_fill.timestamp + timedelta(days=6)
    with pytest.raises(ValueError):
        PortfolioConfig(stop_cooldown_bars=-1)
    with pytest.raises(TypeError):
        PortfolioConfig(trailing_stop="yes")


def test_portfolio_cli_can_test_a_stop_on_the_always_invested_portfolio(tmp_path):
    a = save_json_snapshot(snapshot("AAA", wave()), tmp_path / "a.json")
    b = save_json_snapshot(snapshot("BBB", wave(drift=0.3)), tmp_path / "b.json")
    args = build_portfolio_parser().parse_args(
        [
            "--snapshots", f"{a},{b}",
            "--report", str(tmp_path / "stop.json"),
            "--always-invested", "--stop-loss-pct", "0.05",
            "--trailing-stop", "--stop-cooldown-bars", "5",
        ]
    )

    path, result = asyncio.run(run_portfolio_cli(args, orchestrator_factory=make_orchestrator))

    report = load_portfolio_report(path)
    assert report["always_invested_strategy"] is True
    assert report["portfolio_config"]["trailing_stop"] is True
    assert report["portfolio_config"]["stop_cooldown_bars"] == 5
    assert result.warmup_bars == 0
    assert any(fill.reason == "stop_loss" for fill in result.strategy.fills)
    assert not any(fill.reason == "stop_loss" for fill in result.benchmark.fills)


# --- savings plan ---------------------------------------------------------


def test_money_weighted_return_matches_a_known_rate():
    from backtesting.portfolio import money_weighted_return

    start = datetime(2020, 1, 1)
    one_year = start + timedelta(days=365.25)
    assert money_weighted_return([(start, 100.0)], (one_year, 110.0)) == pytest.approx(10.0)
    # Two deposits of 100, the second after a year; 10 % a year throughout.
    two_years = start + timedelta(days=2 * 365.25)
    final = 100.0 * 1.1**2 + 100.0 * 1.1
    assert money_weighted_return(
        [(start, 100.0), (one_year, 100.0)], (two_years, final)
    ) == pytest.approx(10.0)
    assert money_weighted_return([(start, 100.0)], (one_year, 0.0)) is None


def test_contributions_add_cash_on_schedule_and_count_in_the_return():
    from backtesting.portfolio import run_always_invested

    flat = tuple(
        OHLCVBar(datetime(2024, 1, 1) + timedelta(days=i), 100.0, 100.0, 100.0, 100.0, 1.0)
        for i in range(64)
    )
    result = run_always_invested(
        {"A": flat},
        PortfolioConfig(contribution=1000.0, contribution_bars=21, rebalance_bars=21),
        BacktestConfig(initial_capital=10_000.0, fee_rate=0.0, slippage_rate=0.0, cash_rate=0.0),
    )

    run = result.strategy
    # Bars 21, 42 and 63 after the start bring 3 x 1000.
    assert run.contributed == pytest.approx(3000.0)
    assert run.final_capital == pytest.approx(13_000.0)
    # Flat prices: no gain, whatever the timing.
    assert run.money_weighted_return_pct == pytest.approx(0.0, abs=1e-6)
    assert result.benchmark.contributed == pytest.approx(3000.0)
    # The deposits on rebalancing days are invested at once.
    assert run.final_quantities["A"] == pytest.approx(130.0)


def test_without_rebalance_sells_only_cash_buys_the_underweight_asset():
    from backtesting.portfolio import run_always_invested

    up = tuple(
        OHLCVBar(datetime(2024, 1, 1) + timedelta(days=i), p, p, p, p, 1.0)
        for i, p in enumerate([100.0] * 10 + [200.0] * 33)
    )
    flat = tuple(
        OHLCVBar(b.timestamp, 100.0, 100.0, 100.0, 100.0, 1.0) for b in up
    )
    common = dict(rebalance_bars=21, contribution=500.0, contribution_bars=21)
    costs = BacktestConfig(initial_capital=10_000.0, fee_rate=0.0, slippage_rate=0.0, cash_rate=0.0)

    with_sells = run_always_invested({"A": up, "B": flat}, PortfolioConfig(**common), costs)
    buy_only = run_always_invested(
        {"A": up, "B": flat}, PortfolioConfig(rebalance_sells=False, **common), costs
    )

    assert any(f.side == "SELL" and f.reason == "rebalance" for f in with_sells.strategy.fills)
    assert not any(f.side == "SELL" for f in buy_only.strategy.fills)
    rebalance_buys = [f for f in buy_only.strategy.fills if f.reason == "rebalance"]
    assert rebalance_buys and all(f.asset == "B" for f in rebalance_buys)
    with pytest.raises(ValueError):
        PortfolioConfig(contribution=-1.0)
    with pytest.raises(TypeError):
        PortfolioConfig(rebalance_sells="no")


def test_first_year_vorabpauschale_starts_from_the_previous_year_end():
    from backtesting.portfolio import run_always_invested
    from backtesting.taxes import TaxConfig

    # 2023: 100 until 2023-06-30, then 120 until year end; 2024 flat at 120.
    days = [datetime(2022, 12, 20) + timedelta(days=i) for i in range(400)]
    def price(day):
        if day.year == 2022:
            return 90.0
        return 100.0 if day < datetime(2023, 7, 1) else 120.0
    bars = tuple(OHLCVBar(d, price(d), price(d), price(d), price(d), 1.0) for d in days)
    warmup = next(i for i, d in enumerate(days) if d >= datetime(2023, 3, 1))
    tax = TaxConfig(allowance=0.0, base_rates={2023: 0.03})

    result = run_always_invested(
        {"A": bars},
        PortfolioConfig(warmup_bars=warmup, rebalance_bars=None),
        BacktestConfig(initial_capital=10_000.0, fee_rate=0.0, slippage_rate=0.0, cash_rate=0.0),
        tax_config=tax,
    )

    # 100 units bought in March: start price 90 (last close of 2022),
    # 10 of 12 months -> 100 * 90 * 0.03 * 0.7 * 10/12 = 157.5 deemed income.
    assert result.strategy.taxes_paid == pytest.approx(157.5 * tax.rate)
