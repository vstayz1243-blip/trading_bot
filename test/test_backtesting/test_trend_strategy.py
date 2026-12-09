import asyncio
import math
import pickle
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtesting.cli import (
    _parameter_grid,
    _strategy_config,
    build_parser,
    build_walk_forward_parser,
    run_walk_forward_cli,
)
from backtesting.engine import BacktestEngine
from backtesting.indicators import calculate_trend_indicator_series
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig, TrendStrategyConfig
from backtesting.optimization import (
    ParameterGrid,
    TrendParameterGrid,
    run_grid_search,
)
from backtesting.reporting import (
    load_optimization_report,
    load_walk_forward_report,
    save_optimization_report,
)
from backtesting.service import BacktestService
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)
from backtesting.strategy import SMACrossoverStrategy
from backtesting.task_handler import run_backtest_task, run_walk_forward_task
from backtesting.optimization import OptimizationConfig
from backtesting.walk_forward import WalkForwardConfig, run_walk_forward
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_orchestrator():
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


def price_bars(closes):
    return [
        OHLCVBar(
            timestamp=START + timedelta(days=i),
            open=close,
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000.0,
        )
        for i, close in enumerate(closes)
    ]


def trending_bars(count=400):
    """Two up-trends separated by a decline, so crossovers happen."""
    closes = []
    for i in range(count):
        cycle = math.sin(i / 40.0) * 25.0
        closes.append(100.0 + i * 0.15 + cycle)
    return price_bars(closes)


def make_snapshot(count=400):
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="TREND",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(trending_bars(count)),
    )


GRID = TrendParameterGrid(fast_periods=(5, 10, 20), slow_periods=(20, 40))


# --- configuration and grid ----------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fast_period": 0},
        {"fast_period": True},
        {"fast_period": 50, "slow_period": 50},
        {"fast_period": 60, "slow_period": 50},
    ],
)
def test_trend_config_rejects_invalid_periods(kwargs):
    with pytest.raises(ValueError):
        TrendStrategyConfig(**kwargs)


def test_strategy_names_identify_the_strategy():
    assert StrategyConfig().strategy_name == "sma_rsi"
    assert TrendStrategyConfig().strategy_name == "sma_crossover"


def test_trend_grid_skips_invalid_pairs_in_order():
    assert GRID.candidates() == (
        TrendStrategyConfig(5, 20),
        TrendStrategyConfig(5, 40),
        TrendStrategyConfig(10, 20),
        TrendStrategyConfig(10, 40),
        TrendStrategyConfig(20, 40),
    )

    with pytest.raises(ValueError, match="no valid strategy"):
        TrendParameterGrid(fast_periods=(50,), slow_periods=(20,))

    with pytest.raises(ValueError):
        TrendParameterGrid(fast_periods=(), slow_periods=(20,))


# --- indicators and signals ----------------------------------------------


def test_trend_indicators_are_causal():
    bars = trending_bars(100)
    config = TrendStrategyConfig(5, 20)

    full = calculate_trend_indicator_series(bars, config)
    prefix = calculate_trend_indicator_series(bars[:60], config)

    pd.testing.assert_frame_equal(full.iloc[:60], prefix)
    assert full["sma_slow"].iloc[:19].isna().all()
    assert full["sma_slow"].iloc[19] == pytest.approx(
        sum(bar.close for bar in bars[:20]) / 20
    )


def test_crossover_signals_follow_trend_state():
    index = pd.date_range("2025-01-01", periods=4, tz="UTC")
    indicators = pd.DataFrame(
        {
            "sma_fast": [float("nan"), 2.0, 1.0, 1.0],
            "sma_slow": [1.0, 1.0, 2.0, 1.0],
        },
        index=index,
    )

    signals = SMACrossoverStrategy().generate_signals(indicators)

    assert list(signals) == ["HOLD", "BUY", "SELL", "HOLD"]

    with pytest.raises(ValueError, match="Missing"):
        SMACrossoverStrategy().generate_signals(indicators[["sma_fast"]])


# --- engine ---------------------------------------------------------------


def test_trend_strategy_stays_invested_through_an_uptrend():
    closes = [100.0] * 5 + [100.0 + i for i in range(1, 30)] + [
        129.0 - 2 * i for i in range(1, 20)
    ]
    bars = price_bars(closes)
    config = BacktestConfig(fee_rate=0.0, slippage_rate=0.0)

    result = BacktestEngine(TrendStrategyConfig(3, 5), config).run(bars)

    (trade,) = result.trades
    assert trade.exit_reason == "signal"
    # Entered early in the rise, left after the trend turned.
    assert trade.entry_time < bars[10].timestamp
    assert trade.exit_time > bars[34].timestamp
    assert trade.pnl > 0


def test_trend_strategy_respects_stop_loss_and_reenters():
    closes = [100.0] * 5 + [100.0 + i for i in range(1, 20)]
    bars = price_bars(closes)
    # A sharp intrabar dip on bar 15 falls below the 5% stop of the entry
    # near 101 (stop about 96) while the trend stays up.
    dip = bars[15]
    bars[15] = OHLCVBar(dip.timestamp, dip.open, dip.high, 90.0, dip.close)
    config = BacktestConfig(fee_rate=0.0, slippage_rate=0.0, stop_loss_pct=0.05)

    result = BacktestEngine(TrendStrategyConfig(3, 5), config).run(bars)

    assert [t.exit_reason for t in result.trades] == ["stop_loss"]
    assert result.open_position is not None
    assert result.open_position.entry_time == bars[16].timestamp


def test_engine_rejects_unknown_strategy_config():
    with pytest.raises(TypeError, match="strategy_config"):
        BacktestEngine(strategy_config={"fast_period": 5})


def test_task_handler_accepts_trend_config():
    result = run_backtest_task(
        bars=tuple(trending_bars(120)),
        strategy_config=TrendStrategyConfig(5, 20),
    )

    assert result == BacktestEngine(TrendStrategyConfig(5, 20)).run(
        trending_bars(120)
    )


# --- optimization and walk-forward ---------------------------------------


def test_grid_search_and_walk_forward_rank_trend_candidates():
    bars = trending_bars()

    optimization = run_grid_search(bars, GRID)
    assert {c.strategy_config for c in optimization.candidates} == set(
        GRID.candidates()
    )
    assert isinstance(optimization.best_config, TrendStrategyConfig)

    walk_forward = run_walk_forward(
        bars,
        GRID,
        walk_forward_config=WalkForwardConfig(train_bars=150, test_bars=50),
    )
    assert len(walk_forward.windows) == 5
    # The trend follower is invested out of sample. Positions still open at
    # a window's end are handed to the next window, not counted as trades.
    assert walk_forward.summary.total_return_pct != 0.0
    assert any(
        w.test_result is not None and w.test_result.open_position is not None
        for w in walk_forward.windows
    )
    assert all(
        isinstance(w.best_config, TrendStrategyConfig)
        for w in walk_forward.windows
        if w.best_config
    )


def test_walk_forward_task_result_is_pickleable_and_reportable(tmp_path):
    snapshot = make_snapshot()
    config = OptimizationConfig()
    result = run_grid_search(snapshot.bars, GRID, optimization_config=config)

    path = save_optimization_report(
        tmp_path / "trend.json",
        snapshot=snapshot,
        result=result,
        parameter_grid=GRID,
        optimization_config=config,
        backtest_config=BacktestConfig(),
    )

    report = load_optimization_report(path)
    assert report["parameter_grid"] == {
        "strategy": "sma_crossover",
        "fast_periods": [5, 10, 20],
        "slow_periods": [20, 40],
    }
    assert report["best_config"]["strategy"] == "sma_crossover"
    assert set(report["best_config"]) == {"strategy", "fast_period", "slow_period"}

    wf = run_walk_forward_task(
        bars=snapshot.bars,
        parameter_grid=GRID,
        walk_forward_config=WalkForwardConfig(train_bars=150, test_bars=50),
    )
    assert pickle.loads(pickle.dumps(wf)) == wf


def test_service_runs_trend_walk_forward_in_process_pool():
    async def run_test():
        orchestrator = make_orchestrator()
        service = BacktestService(orchestrator)
        config = WalkForwardConfig(train_bars=150, test_bars=50)

        try:
            task = await service.submit_snapshot_walk_forward(
                make_snapshot(),
                GRID,
                walk_forward_config=config,
            )
            result = await service.wait_for_walk_forward_result(
                task.task_id,
                timeout=60,
            )
            assert result == run_walk_forward(
                make_snapshot().bars,
                GRID,
                walk_forward_config=config,
            )
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


# --- CLI ------------------------------------------------------------------


REQUIRED = ["--snapshot", "s.json", "--report", "r.json"]


def test_cli_builds_trend_config_and_grid():
    config = _strategy_config(
        build_parser().parse_args(
            REQUIRED
            + [
                "--strategy",
                "sma_crossover",
                "--trend-fast-period",
                "10",
                "--trend-slow-period",
                "30",
            ]
        )
    )
    assert config == TrendStrategyConfig(10, 30)

    grid = _parameter_grid(
        build_walk_forward_parser().parse_args(
            REQUIRED
            + [
                "--strategy",
                "sma_crossover",
                "--trend-fast-periods",
                "10,20",
                "--trend-slow-periods",
                "50",
            ]
        )
    )
    assert grid == TrendParameterGrid(fast_periods=(10, 20), slow_periods=(50,))


def test_cli_default_strategy_is_unchanged():
    args = build_walk_forward_parser().parse_args(REQUIRED)

    assert isinstance(_parameter_grid(args), ParameterGrid)
    assert isinstance(_strategy_config(build_parser().parse_args(REQUIRED)), StrategyConfig)


def test_walk_forward_cli_runs_trend_strategy(tmp_path):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "trend.json")
    args = build_walk_forward_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "wf.json"),
            "--strategy",
            "sma_crossover",
            "--trend-fast-periods",
            "5,10",
            "--trend-slow-periods",
            "40",
            "--train-bars",
            "150",
            "--test-bars",
            "50",
            "--timeout",
            "60",
        ]
    )

    written = asyncio.run(
        run_walk_forward_cli(args, orchestrator_factory=make_orchestrator)
    )

    report = load_walk_forward_report(written)
    assert report["parameter_grid"]["strategy"] == "sma_crossover"
    assert all(
        w["best_config"] is None or w["best_config"]["strategy"] == "sma_crossover"
        for w in report["windows"]
    )


def test_open_position_at_training_end_makes_a_trend_candidate_eligible():
    from backtesting.optimization import OptimizationObjective, rank_candidates

    rising = [
        OHLCVBar(
            timestamp=datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
            open=100.0 + i,
            high=101.5 + i,
            low=99.5 + i,
            close=100.5 + i,
            volume=1.0,
        )
        for i in range(120)
    ]

    (score,) = rank_candidates(
        rising,
        [TrendStrategyConfig(5, 20)],
        backtest_config=BacktestConfig(),
        objective=OptimizationObjective.SHARPE_RATIO,
        min_train_trades=1,
    )

    assert score.train_summary.total_trades == 0
    assert score.eligible


def test_training_warmup_scores_long_periods_on_the_whole_segment():
    from backtesting.optimization import OptimizationObjective, rank_candidates

    bars = [
        OHLCVBar(
            timestamp=datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
            open=100.0 + i,
            high=101.5 + i,
            low=99.5 + i,
            close=100.5 + i,
            volume=1.0,
        )
        for i in range(260)
    ]
    kwargs = dict(
        backtest_config=BacktestConfig(),
        objective=OptimizationObjective.TOTAL_RETURN,
        min_train_trades=0,
    )

    (cold,) = rank_candidates(bars[200:], [TrendStrategyConfig(50, 200)], **kwargs)
    (warm,) = rank_candidates(
        bars, [TrendStrategyConfig(50, 200)], warmup_bars=200, **kwargs
    )

    assert cold.train_summary.total_return_pct == 0.0
    assert warm.train_summary.total_return_pct > 0.0
    assert TrendStrategyConfig(50, 200).lookback_bars == 200
    assert StrategyConfig(5, 20, 14).lookback_bars == 20
    assert StrategyConfig(5, 10, 14).lookback_bars == 15


# --- carrying positions across runs ---------------------------------------


@pytest.mark.parametrize("stop_loss_pct", [None, 0.05])
def test_chained_runs_match_one_continuous_run(stop_loss_pct):
    bars = trending_bars()
    config = TrendStrategyConfig(10, 40)
    backtest_config = BacktestConfig(stop_loss_pct=stop_loss_pct)
    split = 230

    continuous = BacktestEngine(config, backtest_config).run(bars, warmup_bars=100)
    first = BacktestEngine(config, backtest_config).run(bars[:split], warmup_bars=100)
    assert first.open_position is not None
    second = BacktestEngine(
        config, BacktestConfig(initial_capital=first.final_capital, stop_loss_pct=stop_loss_pct)
    ).run(bars[:], warmup_bars=split, initial_position=first.open_position)

    assert first.equity_curve + second.equity_curve == pytest.approx(
        continuous.equity_curve
    )
    assert second.final_capital == pytest.approx(continuous.final_capital)
    chained_trades = first.trades + second.trades
    assert [t.entry_time for t in chained_trades] == [
        t.entry_time for t in continuous.trades
    ]
    assert [t.pnl for t in chained_trades] == pytest.approx(
        [t.pnl for t in continuous.trades]
    )


def test_initial_position_is_validated():
    bars = trending_bars()
    first = BacktestEngine(TrendStrategyConfig(10, 40)).run(bars[:230], warmup_bars=100)
    assert first.open_position is not None
    too_small = BacktestConfig(initial_capital=first.open_position.liquidation_value / 2)

    with pytest.raises(ValueError, match="liquidation value"):
        BacktestEngine(TrendStrategyConfig(10, 40), too_small).run(
            bars, warmup_bars=230, initial_position=first.open_position
        )
    with pytest.raises(TypeError, match="OpenPosition"):
        BacktestEngine(TrendStrategyConfig(10, 40)).run(
            bars, warmup_bars=230, initial_position="position"
        )


def test_walk_forward_holds_positions_across_window_boundaries():
    bars = trending_bars(600)
    grid = TrendParameterGrid(fast_periods=(10,), slow_periods=(40,))
    wf_config = WalkForwardConfig(train_bars=150, test_bars=50)

    result = run_walk_forward(bars, grid, walk_forward_config=wf_config)
    first_test = result.windows[0].test_start
    start = next(i for i, b in enumerate(bars) if b.timestamp == first_test)
    continuous = BacktestEngine(TrendStrategyConfig(10, 40)).run(
        bars[: start + len(result.equity_curve)], warmup_bars=start
    )

    # With one candidate selected in every window, chaining the windows is
    # the same as running the strategy without interruption: no sale and
    # re-entry, and therefore no extra fees, at the window boundaries.
    assert all(w.best_config is not None for w in result.windows)
    assert result.equity_curve == pytest.approx(continuous.equity_curve)
    assert result.summary.total_trades == continuous.total_trades


# --- interest on cash ------------------------------------------------------


@pytest.mark.parametrize("cash_rate", [-0.01, 1.0, True, "0.02"])
def test_cash_rate_is_validated(cash_rate):
    with pytest.raises(ValueError, match="cash_rate"):
        BacktestConfig(cash_rate=cash_rate)


def test_idle_cash_compounds_over_calendar_time():
    falling = price_bars([200.0 - i * 0.2 for i in range(366)])
    config = BacktestConfig(initial_capital=10_000.0, cash_rate=0.04)

    result = BacktestEngine(TrendStrategyConfig(5, 20), config).run(falling)

    assert result.total_trades == 0 and result.open_position is None
    years = 365 / 365.25
    assert result.final_capital == pytest.approx(10_000.0 * 1.04**years)
    assert BacktestEngine(TrendStrategyConfig(5, 20)).run(falling).final_capital == 10_000.0


def test_chained_runs_with_cash_interest_match_one_continuous_run():
    bars = trending_bars()
    config = TrendStrategyConfig(10, 40)
    split = 230

    continuous = BacktestEngine(config, BacktestConfig(cash_rate=0.03)).run(
        bars, warmup_bars=100
    )
    first = BacktestEngine(config, BacktestConfig(cash_rate=0.03)).run(
        bars[:split], warmup_bars=100
    )
    second = BacktestEngine(
        config, BacktestConfig(initial_capital=first.final_capital, cash_rate=0.03)
    ).run(bars, warmup_bars=split, initial_position=first.open_position)

    assert first.equity_curve + second.equity_curve == pytest.approx(
        continuous.equity_curve
    )
    assert continuous.final_capital > BacktestEngine(config).run(
        bars, warmup_bars=100
    ).final_capital


def test_buy_and_hold_pays_interest_on_cash_beside_a_capped_position():
    from backtesting.benchmark import run_buy_and_hold

    bars = price_bars([100.0] * 366)
    capped = BacktestConfig(max_order_value=4_000.0, cash_rate=0.05)

    with_interest = run_buy_and_hold(bars, capped)
    without = run_buy_and_hold(bars, BacktestConfig(max_order_value=4_000.0))

    gained = with_interest.final_capital - without.final_capital
    assert gained == pytest.approx(
        (10_000.0 - 4_000.0 * 1.001) * (1.05 ** (365 / 365.25) - 1), rel=1e-6
    )


def test_cli_passes_cash_rate_into_backtest_config_and_report(tmp_path):
    from backtesting.cli import _backtest_config
    from backtesting.reporting import _backtest_config_to_dict

    args = build_parser().parse_args(REQUIRED + ["--cash-rate", "0.02"])

    config = _backtest_config(args)

    assert config.cash_rate == 0.02
    assert _backtest_config_to_dict(config)["cash_rate"] == 0.02
    assert _backtest_config(build_parser().parse_args(REQUIRED)).cash_rate == 0.0


def test_walk_forward_windows_without_selection_earn_cash_interest():
    bars = trending_bars(400)
    wf_config = WalkForwardConfig(train_bars=150, test_bars=50, min_train_trades=10_000)

    idle = run_walk_forward(
        bars, GRID, BacktestConfig(cash_rate=0.03), walk_forward_config=wf_config
    )

    assert all(w.best_config is None for w in idle.windows)
    days = (idle.windows[-1].test_end - idle.windows[0].test_start).days + 1
    assert idle.windows[-1].ending_capital == pytest.approx(
        10_000.0 * 1.03 ** (days / 365.25)
    )
    assert len(idle.equity_curve) == sum(w.test_bars for w in idle.windows)
    assert idle.windows[1].starting_capital == idle.windows[0].ending_capital
