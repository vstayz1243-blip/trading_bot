import asyncio
import json
import math
import pickle
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.benchmark import run_buy_and_hold
from backtesting.cli import build_walk_forward_parser, main, run_walk_forward_cli
from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.optimization import (
    OptimizationObjective,
    ParameterGrid,
    rank_candidates,
)
from backtesting.reporting import (
    BacktestReportError,
    load_optimization_report,
    load_walk_forward_report,
    save_walk_forward_report,
)
from backtesting.service import BacktestService
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
    snapshot_checksum,
)
from backtesting.task_handler import run_walk_forward_task
from backtesting.walk_forward import (
    WalkForwardConfig,
    WindowBounds,
    build_windows,
    run_walk_forward,
)
from computing.models import TaskStatus, TaskType
from computing.orchestrator import ComputingOrchestrator
from computing.resource_manager import ResourceManager
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_bars(count: int = 400) -> list[OHLCVBar]:
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars = []
    for index in range(count):
        close = 100.0 + index * 0.5 + 4.0 * math.sin(index / 1.5)
        open_ = close - 0.3 * math.cos(index / 1.5)
        bars.append(
            OHLCVBar(
                timestamp=start + timedelta(days=index),
                open=open_,
                high=max(open_, close) + 0.5,
                low=min(open_, close) - 0.5,
                close=close,
                volume=1_000.0,
            )
        )
    return bars


def make_snapshot(count: int = 400) -> HistoricalDataSnapshot:
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="TEST",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 3, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(make_bars(count)),
    )


GRID = ParameterGrid(
    sma_fast_periods=(3, 5),
    sma_slow_periods=(10, 20),
    rsi_periods=(5, 7),
    rsi_entry_levels=(30.0, 40.0),
    rsi_exit_levels=(60.0,),
)
CONFIG = WalkForwardConfig(train_bars=120, test_bars=60)


def make_orchestrator() -> ComputingOrchestrator:
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


# --- windows and configuration -------------------------------------------


def test_rolling_windows_are_consecutive_and_only_complete():
    windows = build_windows(310, WalkForwardConfig(train_bars=100, test_bars=50))

    assert windows == (
        WindowBounds(0, 100, 100, 150),
        WindowBounds(50, 150, 150, 200),
        WindowBounds(100, 200, 200, 250),
        WindowBounds(150, 250, 250, 300),
    )


def test_anchored_windows_grow_from_first_bar():
    windows = build_windows(
        200,
        WalkForwardConfig(train_bars=100, test_bars=50, anchored=True),
    )

    assert [(w.train_start, w.train_end) for w in windows] == [(0, 100), (0, 150)]


def test_windows_require_enough_bars_and_respect_limit():
    with pytest.raises(ValueError, match="not enough"):
        build_windows(150, WalkForwardConfig(train_bars=100, test_bars=51))

    with pytest.raises(ValueError, match="limit is 2"):
        build_windows(
            400,
            WalkForwardConfig(train_bars=100, test_bars=50, max_windows=2),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_bars": 1},
        {"test_bars": 0},
        {"test_bars": True},
        {"anchored": 1},
        {"objective": "sharpe_ratio"},
        {"min_train_trades": -1},
        {"max_candidates": 0},
        {"max_windows": 10_000},
    ],
)
def test_walk_forward_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        WalkForwardConfig(**kwargs)


# --- buy-and-hold benchmark ----------------------------------------------


def test_buy_and_hold_applies_fees_and_slippage():
    bars = make_bars(30)
    config = BacktestConfig(
        initial_capital=1_000.0,
        fee_rate=0.01,
        slippage_rate=0.002,
    )

    result = run_buy_and_hold(bars, config)

    entry_price = bars[0].open * 1.002
    quantity = 1_000.0 / (entry_price * 1.01)
    expected_final = quantity * bars[-1].close * 0.998 * 0.99
    assert result.final_capital == pytest.approx(expected_final)
    assert result.open_position.quantity == pytest.approx(quantity)
    assert len(result.equity_curve) == 30
    assert result.total_trades == 0


def test_buy_and_hold_on_flat_prices_loses_only_costs():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    bars = [
        OHLCVBar(start + timedelta(days=i), 100.0, 100.0, 100.0, 100.0)
        for i in range(5)
    ]

    result = run_buy_and_hold(bars, BacktestConfig(fee_rate=0.0, slippage_rate=0.0))

    assert result.total_return_pct == pytest.approx(0.0)
    assert result.max_drawdown_pct == pytest.approx(0.0)


# --- walk-forward run -----------------------------------------------------


def test_walk_forward_chains_capital_across_windows():
    bars = make_bars()
    backtest_config = BacktestConfig(initial_capital=5_000.0)

    result = run_walk_forward(bars, GRID, backtest_config, CONFIG)

    assert len(result.windows) == 4
    assert len(result.equity_curve) == 4 * 60
    assert result.windows[0].starting_capital == pytest.approx(5_000.0)

    for previous, current in zip(result.windows, result.windows[1:]):
        assert previous.test_end < current.test_start
        assert current.starting_capital == previous.ending_capital

    for window in result.windows:
        assert window.train_end < window.test_start
        assert window.test_bars == 60

    final_capital = result.windows[-1].ending_capital
    assert result.equity_curve[-1] == pytest.approx(final_capital)
    assert result.summary.total_return_pct == pytest.approx(
        (final_capital / 5_000.0 - 1.0) * 100.0
    )
    assert result.summary.total_trades == sum(
        w.test_result.total_trades for w in result.windows if w.test_result
    )


def test_each_window_selects_on_its_training_data_only():
    bars = make_bars()
    backtest_config = BacktestConfig()

    result = run_walk_forward(bars, GRID, backtest_config, CONFIG)

    lookback = max(candidate.lookback_bars for candidate in GRID.candidates())
    carried = None
    for window, bounds in zip(result.windows, build_windows(len(bars), CONFIG)):
        # Training is warmed up with earlier bars only; it never reaches
        # train_end, so the test segment cannot influence the selection.
        warmup_start = max(0, bounds.train_start - lookback)
        ranked = rank_candidates(
            bars[warmup_start:bounds.train_end],
            GRID.candidates(),
            backtest_config=backtest_config,
            objective=CONFIG.objective,
            min_train_trades=CONFIG.min_train_trades,
            warmup_bars=bounds.train_start - warmup_start,
        )
        assert window.best_candidate == ranked[0]

        expected = BacktestEngine(
            window.best_config,
            BacktestConfig(initial_capital=window.starting_capital),
        ).run(
            bars[bounds.train_start:bounds.test_end],
            warmup_bars=bounds.test_start - bounds.train_start,
            initial_position=carried,
        )
        assert window.test_result == expected
        assert len(window.test_result.equity_curve) == window.test_bars
        carried = expected.open_position


def test_future_bars_do_not_change_earlier_windows():
    bars = make_bars()
    altered = bars[:340] + [
        OHLCVBar(
            timestamp=bar.timestamp,
            open=bar.open * 2,
            high=bar.high * 2,
            low=bar.low * 2,
            close=bar.close * 2,
            volume=bar.volume,
        )
        for bar in bars[340:]
    ]

    original = run_walk_forward(bars, GRID, walk_forward_config=CONFIG)
    changed = run_walk_forward(altered, GRID, walk_forward_config=CONFIG)

    # Bars from index 340 only belong to the last test window (300-360).
    assert original.windows[:3] == changed.windows[:3]
    assert original.windows[3].best_candidate == changed.windows[3].best_candidate
    assert original.windows[3].test_result != changed.windows[3].test_result


def test_windows_without_eligible_candidate_stay_in_cash():
    config = WalkForwardConfig(train_bars=120, test_bars=60, min_train_trades=10_000)

    result = run_walk_forward(make_bars(), GRID, walk_forward_config=config)

    assert all(w.best_candidate is None for w in result.windows)
    assert set(result.equity_curve) == {10_000.0}
    assert result.summary.total_return_pct == 0.0
    assert result.stability.windows_with_selection == 0
    assert result.stability.most_common_config is None


def test_benchmark_covers_out_of_sample_range():
    bars = make_bars()
    backtest_config = BacktestConfig()

    result = run_walk_forward(bars, GRID, backtest_config, CONFIG)

    benchmark = run_buy_and_hold(bars[120:360], backtest_config)
    assert result.benchmark.total_return_pct == pytest.approx(
        benchmark.total_return_pct
    )
    assert result.benchmark_equity_curve == benchmark.equity_curve
    assert result.excess_return_pct == pytest.approx(
        result.summary.total_return_pct - benchmark.total_return_pct
    )


def test_parameter_stability_counts_selected_configs():
    result = run_walk_forward(make_bars(), GRID, walk_forward_config=CONFIG)
    selected = [w.best_config for w in result.windows if w.best_config]

    stability = result.stability
    assert stability.windows == 4
    assert stability.windows_with_selection == len(selected)
    assert stability.distinct_configs == len(set(selected))
    assert stability.most_common_count == selected.count(
        stability.most_common_config
    )


def test_total_return_objective_is_supported():
    config = WalkForwardConfig(
        train_bars=120,
        test_bars=60,
        objective=OptimizationObjective.TOTAL_RETURN,
    )

    result = run_walk_forward(make_bars(), GRID, walk_forward_config=config)

    assert result.objective is OptimizationObjective.TOTAL_RETURN
    for window in result.windows:
        if window.best_candidate:
            assert window.best_candidate.score == (
                window.best_candidate.train_summary.total_return_pct
            )


# --- computing integration ------------------------------------------------


def test_walk_forward_is_a_heavy_cpu_task():
    assert TaskType.WALK_FORWARD_OPTIMIZATION in ResourceManager.CPU_TASK_TYPES
    assert TaskType.WALK_FORWARD_OPTIMIZATION in ResourceManager.HEAVY_TASK_TYPES


def test_task_handler_validates_payload_and_result_is_pickleable():
    with pytest.raises(ValueError):
        run_walk_forward_task(bars=[], parameter_grid=GRID)

    with pytest.raises(TypeError):
        run_walk_forward_task(bars=make_bars(), parameter_grid=GRID,
                              walk_forward_config={"train_bars": 10})

    result = run_walk_forward_task(
        bars=tuple(make_bars()),
        parameter_grid=GRID,
        walk_forward_config=CONFIG,
    )
    assert pickle.loads(pickle.dumps(result)) == result
    pickle.dumps(run_walk_forward_task)


def test_service_runs_snapshot_walk_forward_in_process_pool():
    async def run_test():
        orchestrator = make_orchestrator()
        service = BacktestService(orchestrator)
        snapshot = make_snapshot()

        try:
            task = await service.submit_snapshot_walk_forward(
                snapshot,
                GRID,
                walk_forward_config=CONFIG,
            )
            result = await service.wait_for_walk_forward_result(
                task.task_id,
                timeout=60,
            )

            assert task.task_type is TaskType.WALK_FORWARD_OPTIMIZATION
            assert task.status is TaskStatus.COMPLETED
            assert result == run_walk_forward(
                snapshot.bars,
                GRID,
                walk_forward_config=CONFIG,
            )
            assert task.metadata["historical_snapshot"]["ticker"] == "TEST"
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


def test_service_rejects_too_few_bars_before_submission():
    async def run_test():
        orchestrator = make_orchestrator()
        service = BacktestService(orchestrator)

        try:
            with pytest.raises(ValueError, match="not enough"):
                await service.submit_walk_forward(
                    make_bars(100),
                    GRID,
                    walk_forward_config=CONFIG,
                )
        finally:
            await orchestrator.shutdown()

    asyncio.run(run_test())


# --- report and CLI -------------------------------------------------------


def save_report(tmp_path):
    snapshot = make_snapshot()
    backtest_config = BacktestConfig()
    result = run_walk_forward(snapshot.bars, GRID, backtest_config, CONFIG)
    path = save_walk_forward_report(
        tmp_path / "walk-forward.json",
        snapshot=snapshot,
        result=result,
        parameter_grid=GRID,
        walk_forward_config=CONFIG,
        backtest_config=backtest_config,
        generated_at=datetime(2025, 4, 1, tzinfo=timezone.utc),
    )
    return path, snapshot, result


def test_walk_forward_report_round_trips(tmp_path):
    path, snapshot, result = save_report(tmp_path)

    report = load_walk_forward_report(path)

    assert report["report_type"] == "walk_forward_optimization"
    assert report["snapshot"]["checksum_sha256"] == snapshot_checksum(snapshot)
    assert report["walk_forward_config"]["train_bars"] == 120
    assert len(report["windows"]) == len(result.windows)
    assert report["windows"][0]["test_start"] == (
        result.windows[0].test_start.isoformat()
    )
    assert report["out_of_sample"]["total_return_pct"] == (
        result.summary.total_return_pct
    )
    assert report["benchmark_buy_and_hold"]["total_return_pct"] == (
        result.benchmark.total_return_pct
    )
    assert report["excess_return_pct"] == result.excess_return_pct
    assert len(report["equity_curve"]) == len(result.equity_curve)


def test_walk_forward_report_detects_tampering_and_wrong_type(tmp_path):
    path, _, _ = save_report(tmp_path)

    with pytest.raises(BacktestReportError, match="report type"):
        load_optimization_report(path)

    document = json.loads(path.read_text(encoding="utf-8"))
    document["excess_return_pct"] = 999.0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(BacktestReportError, match="checksum does not match"):
        load_walk_forward_report(path)


def test_walk_forward_cli_writes_verified_report(tmp_path):
    snapshot = make_snapshot()
    snapshot_path = save_json_snapshot(snapshot, tmp_path / "test.json")
    args = build_walk_forward_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "reports" / "wf.json"),
            "--sma-fast-periods",
            "3,5",
            "--sma-slow-periods",
            "10,20",
            "--rsi-periods",
            "5,7",
            "--rsi-entry-levels",
            "30,40",
            "--rsi-exit-levels",
            "60",
            "--train-bars",
            "120",
            "--test-bars",
            "60",
            "--anchored",
            "--timeout",
            "60",
        ]
    )

    written = asyncio.run(
        run_walk_forward_cli(args, orchestrator_factory=make_orchestrator)
    )

    report = load_walk_forward_report(written)
    expected = run_walk_forward(
        snapshot.bars,
        GRID,
        walk_forward_config=WalkForwardConfig(
            train_bars=120,
            test_bars=60,
            anchored=True,
        ),
    )
    assert report["walk_forward_config"]["anchored"] is True
    assert report["out_of_sample"]["total_return_pct"] == pytest.approx(
        expected.summary.total_return_pct
    )


def test_walk_forward_cli_reports_too_few_bars_as_usage_error(tmp_path, capsys):
    snapshot_path = save_json_snapshot(make_snapshot(100), tmp_path / "test.json")

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "walk-forward",
                "--snapshot",
                str(snapshot_path),
                "--report",
                str(tmp_path / "out.json"),
                "--sma-fast-periods",
                "3",
                "--sma-slow-periods",
                "10",
            ]
        )

    assert exit_info.value.code == 2
    assert "not enough" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


def test_slow_indicators_can_trade_from_the_first_test_bar():
    """A slow SMA longer than the test window must still produce trades."""
    grid = ParameterGrid(
        sma_fast_periods=(3,),
        sma_slow_periods=(100,),
        rsi_periods=(5,),
        rsi_entry_levels=(40.0,),
        rsi_exit_levels=(60.0,),
    )
    config = WalkForwardConfig(train_bars=150, test_bars=50)

    result = run_walk_forward(make_bars(), grid, walk_forward_config=config)

    assert sum(
        w.test_result.total_trades for w in result.windows if w.test_result
    ) > 0
