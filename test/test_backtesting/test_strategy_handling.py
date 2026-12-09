import asyncio
import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from backtesting import grids, optimization
from backtesting.cli import (
    _strategy_config,
    _task_metadata,
    _wait_with_resource_hint,
    build_compare_parser,
    build_parser,
    format_comparison,
    format_strategies,
    main,
    run_backtest,
    run_comparison,
)
from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig, TrendStrategyConfig
from backtesting.optimization import OptimizationConfig, run_grid_search
from backtesting.reporting import (
    BacktestReportError,
    load_backtest_report,
    load_report,
    load_strategy_comparison_report,
    save_optimization_report,
    save_walk_forward_report,
    strategy_config_from_report,
)
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
)
from backtesting.strategies import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    create_strategy,
    get_strategy_spec,
    parameter_grid_from_dict,
    parameter_grid_to_dict,
    spec_for_config,
    spec_for_grid,
    strategy_config_from_dict,
    strategy_config_to_dict,
)
from backtesting.strategy import SMACrossoverStrategy, SMARsiStrategy
from backtesting.walk_forward import WalkForwardConfig, run_walk_forward
from computing.models import TaskStatus
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
SMA_RSI_GRID = grids.ParameterGrid(
    sma_fast_periods=(3, 5),
    sma_slow_periods=(10, 20),
    rsi_periods=(5, 7),
    rsi_entry_levels=(30.0, 40.0),
    rsi_exit_levels=(60.0,),
)
TREND_GRID = grids.TrendParameterGrid(fast_periods=(5, 10), slow_periods=(20, 40))
WF = WalkForwardConfig(train_bars=150, test_bars=50)


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_orchestrator():
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=2,
            max_llm_parallel=1,
            max_total_tasks=4,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


def make_snapshot(count=400):
    bars = []
    for i in range(count):
        close = 100.0 + i * 0.3 + 6.0 * math.sin(i / 1.5) + 15.0 * math.sin(i / 40)
        open_ = close - 0.3 * math.cos(i / 1.5)
        bars.append(
            OHLCVBar(
                timestamp=START + timedelta(days=i),
                open=open_,
                high=max(open_, close) + 0.5,
                low=min(open_, close) - 0.5,
                close=close,
                volume=1_000.0,
            )
        )
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="MIX",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )


# --- registry -------------------------------------------------------------


def test_registry_describes_every_strategy():
    assert DEFAULT_STRATEGY in STRATEGIES
    assert set(STRATEGIES) == {"sma_rsi", "sma_crossover"}
    for name, spec in STRATEGIES.items():
        assert spec.name == name
        assert spec.description
        default_config = spec.config_type()
        assert default_config.strategy_name == name
        assert spec_for_config(default_config) is spec
        assert spec_for_grid(spec.grid_type()) is spec


def test_registry_creates_matching_strategies():
    assert isinstance(create_strategy(StrategyConfig()), SMARsiStrategy)
    assert isinstance(create_strategy(TrendStrategyConfig()), SMACrossoverStrategy)

    with pytest.raises(TypeError, match="StrategyConfig"):
        create_strategy("sma_rsi")

    with pytest.raises(TypeError, match="needs a TrendStrategyConfig"):
        get_strategy_spec("sma_crossover").create(StrategyConfig())

    with pytest.raises(ValueError, match="Unknown strategy"):
        get_strategy_spec("momentum")


def test_grids_are_still_importable_from_optimization():
    assert optimization.ParameterGrid is grids.ParameterGrid
    assert optimization.TrendParameterGrid is grids.TrendParameterGrid


@pytest.mark.parametrize("config", [StrategyConfig(5, 10, 3, 35.0, 65.0), TrendStrategyConfig(10, 30)])
def test_strategy_configs_round_trip(config):
    data = strategy_config_to_dict(config)

    assert data["strategy"] == config.strategy_name
    assert strategy_config_from_dict(json.loads(json.dumps(data))) == config


@pytest.mark.parametrize("grid", [SMA_RSI_GRID, TREND_GRID])
def test_parameter_grids_round_trip(grid):
    data = parameter_grid_to_dict(grid)

    assert parameter_grid_from_dict(json.loads(json.dumps(data))) == grid


def test_config_without_strategy_name_is_read_as_sma_rsi():
    legacy = {
        "sma_fast_period": 5,
        "sma_slow_period": 10,
        "rsi_period": 3,
        "rsi_entry_level": 30,
        "rsi_exit_level": 70,
    }

    config = strategy_config_from_dict(legacy)

    assert config == StrategyConfig(5, 10, 3, 30.0, 70.0)
    assert isinstance(config.rsi_entry_level, float)


@pytest.mark.parametrize(
    "data",
    [
        {"strategy": "sma_crossover", "fast_period": 10, "slow_period": 30, "extra": 1},
        {"strategy": "unknown"},
        {"strategy": "sma_crossover", "fast_period": 40, "slow_period": 30},
        ["not", "a", "mapping"],
    ],
)
def test_invalid_strategy_dicts_are_rejected(data):
    with pytest.raises(ValueError):
        strategy_config_from_dict(data)


def test_invalid_grid_dicts_are_rejected():
    with pytest.raises(ValueError, match="lists"):
        parameter_grid_from_dict({"strategy": "sma_crossover", "fast_periods": 5})
    with pytest.raises(ValueError, match="Unknown"):
        parameter_grid_from_dict({"strategy": "sma_crossover", "speed": [1]})


def test_engine_uses_the_registry():
    bars = list(make_snapshot(120).bars)

    trend = BacktestEngine(TrendStrategyConfig(5, 20)).run(bars)
    sma_rsi = BacktestEngine(StrategyConfig(5, 20, 7)).run(bars)

    assert trend != sma_rsi
    assert isinstance(BacktestEngine(TrendStrategyConfig()).strategy, SMACrossoverStrategy)


# --- strategy configs from reports ---------------------------------------


def test_strategy_config_from_optimization_and_walk_forward_reports(tmp_path):
    snapshot = make_snapshot()
    optimization_result = run_grid_search(snapshot.bars, TREND_GRID)
    optimization_path = save_optimization_report(
        tmp_path / "opt.json",
        snapshot=snapshot,
        result=optimization_result,
        parameter_grid=TREND_GRID,
        optimization_config=OptimizationConfig(),
        backtest_config=BacktestConfig(),
    )
    wf_result = run_walk_forward(snapshot.bars, SMA_RSI_GRID, walk_forward_config=WF)
    wf_path = save_walk_forward_report(
        tmp_path / "wf.json",
        snapshot=snapshot,
        result=wf_result,
        parameter_grid=SMA_RSI_GRID,
        walk_forward_config=WF,
        backtest_config=BacktestConfig(),
    )

    assert strategy_config_from_report(load_report(optimization_path)) == (
        optimization_result.best_config
    )
    latest = [w.best_config for w in wf_result.windows if w.best_config][-1]
    assert strategy_config_from_report(load_report(wf_path)) == latest
    assert strategy_config_from_report(
        load_report(wf_path), selection="most_common"
    ) == wf_result.stability.most_common_config

    with pytest.raises(ValueError, match="selection"):
        strategy_config_from_report(load_report(wf_path), selection="best")


def test_report_without_selection_raises_report_error(tmp_path):
    snapshot = make_snapshot()
    config = OptimizationConfig(min_train_trades=10_000)
    result = run_grid_search(snapshot.bars, TREND_GRID, optimization_config=config)
    path = save_optimization_report(
        tmp_path / "none.json",
        snapshot=snapshot,
        result=result,
        parameter_grid=TREND_GRID,
        optimization_config=config,
        backtest_config=BacktestConfig(),
    )

    with pytest.raises(BacktestReportError, match="no selected"):
        strategy_config_from_report(load_report(path))


def test_load_report_rejects_unknown_types(tmp_path):
    from backtesting.reporting import _canonical_json, _checksum

    payload = {"schema_version": 1, "report_type": "mystery"}
    path = tmp_path / "mystery.json"
    path.write_text(
        _canonical_json({**payload, "checksum_sha256": _checksum(payload)}),
        encoding="utf-8",
    )

    with pytest.raises(BacktestReportError, match="Unknown report type"):
        load_report(path)


def test_backtest_cli_reuses_a_reports_configuration(tmp_path):
    snapshot = make_snapshot()
    snapshot_path = save_json_snapshot(snapshot, tmp_path / "mix.json")
    result = run_grid_search(snapshot.bars, TREND_GRID)
    optimization_path = save_optimization_report(
        tmp_path / "opt.json",
        snapshot=snapshot,
        result=result,
        parameter_grid=TREND_GRID,
        optimization_config=OptimizationConfig(),
        backtest_config=BacktestConfig(),
    )
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "backtest.json"),
            "--strategy-from-report",
            str(optimization_path),
            "--timeout",
            "60",
        ]
    )

    assert _strategy_config(args) == result.best_config

    written = asyncio.run(run_backtest(args, orchestrator_factory=make_orchestrator))
    report = load_backtest_report(written)
    assert report["strategy_config"] == strategy_config_to_dict(result.best_config)


def test_backtest_cli_reports_bad_report_as_usage_error(tmp_path, capsys):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "mix.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--snapshot",
                str(snapshot_path),
                "--report",
                str(tmp_path / "out.json"),
                "--strategy-from-report",
                str(broken),
            ]
        )

    assert exit_info.value.code == 2
    assert "checksum" in capsys.readouterr().err


# --- comparison -----------------------------------------------------------


def compare_args(tmp_path, *extra):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "mix.json")
    return build_compare_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "compare.json"),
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
            "--trend-fast-periods",
            "5,10",
            "--trend-slow-periods",
            "20,40",
            "--train-bars",
            "150",
            "--test-bars",
            "50",
            "--timeout",
            "60",
            *extra,
        ]
    )


def test_compare_runs_each_strategy_on_identical_windows(tmp_path):
    args = compare_args(tmp_path)

    path, results = asyncio.run(
        run_comparison(args, orchestrator_factory=make_orchestrator)
    )

    snapshot = make_snapshot()
    assert results["sma_rsi"] == run_walk_forward(
        snapshot.bars, SMA_RSI_GRID, walk_forward_config=WF
    )
    assert results["sma_crossover"] == run_walk_forward(
        snapshot.bars, TREND_GRID, walk_forward_config=WF
    )

    report = load_strategy_comparison_report(path)
    assert set(report["strategies"]) == {"sma_rsi", "sma_crossover"}
    sharpe = {
        name: entry["out_of_sample"]["sharpe_ratio"]
        for name, entry in report["strategies"].items()
    }
    assert report["ranking"] == sorted(sharpe, key=lambda name: -sharpe[name])
    assert report["benchmark_buy_and_hold"]["total_return_pct"] == (
        results["sma_rsi"].benchmark.total_return_pct
    )

    best = strategy_config_from_report(load_report(path))
    assert best.strategy_name == report["ranking"][0]
    trend = strategy_config_from_report(load_report(path), strategy="sma_crossover")
    assert isinstance(trend, TrendStrategyConfig)

    table = format_comparison(results)
    assert "sma_rsi" in table and "sma_crossover" in table and "buy_and_hold" in table


def test_compare_accepts_a_subset_and_rejects_unknown_names(tmp_path, capsys):
    args = compare_args(tmp_path, "--strategies", "sma_crossover")
    path, results = asyncio.run(
        run_comparison(args, orchestrator_factory=make_orchestrator)
    )
    assert list(results) == ["sma_crossover"]
    assert load_strategy_comparison_report(path)["ranking"] == ["sma_crossover"]

    with pytest.raises(SystemExit):
        build_compare_parser().parse_args(
            ["--snapshot", "s", "--report", "r", "--strategies", "sma_rsi,momentum"]
        )
    assert "unknown strategy 'momentum'" in capsys.readouterr().err


def test_strategies_command_lists_registry(capsys):
    assert main(["strategies"]) == 0

    output = capsys.readouterr().out
    assert output.strip() == format_strategies()
    for name in STRATEGIES:
        assert name in output
    assert "fast_period=50" in output


# --- resources ------------------------------------------------------------


def test_task_metadata_adds_validated_memory_estimate():
    args = build_compare_parser().parse_args(
        ["--snapshot", "s", "--report", "r", "--estimated-memory-mb", "256"]
    )
    assert _task_metadata(args)["estimated_memory_mb"] == 256

    args.estimated_memory_mb = 0
    with pytest.raises(ValueError, match="estimated_memory_mb"):
        _task_metadata(args)

    args.estimated_memory_mb = None
    assert "estimated_memory_mb" not in _task_metadata(args)


class StatusOrchestrator:
    def __init__(self, status):
        self.status = status

    def get_task_status(self, task_id):
        return self.status


def test_resource_hint_is_printed_only_while_tasks_wait(capsys):
    async def slow_result():
        await asyncio.sleep(0.05)
        return "done"

    result = asyncio.run(
        _wait_with_resource_hint(
            StatusOrchestrator(TaskStatus.QUEUED),
            ["task"],
            slow_result(),
            hint_after=0.01,
        )
    )
    assert result == "done"
    assert "waiting for free resources" in capsys.readouterr().err

    asyncio.run(
        _wait_with_resource_hint(
            StatusOrchestrator(TaskStatus.RUNNING),
            ["task"],
            slow_result(),
            hint_after=0.01,
        )
    )
    assert capsys.readouterr().err == ""


def test_plain_backtest_passes_memory_estimate_to_the_task(tmp_path):
    snapshot_path = save_json_snapshot(make_snapshot(120), tmp_path / "mix.json")
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "bt.json"),
            "--estimated-memory-mb",
            "128",
            "--timeout",
            "60",
        ]
    )
    submitted = {}

    class RecordingOrchestrator(ComputingOrchestrator):
        async def submit_task(self, task_type, payload=None, priority=None, metadata=None):
            submitted.update(metadata or {})
            return await super().submit_task(task_type, payload, metadata=metadata)

    def factory():
        return RecordingOrchestrator(
            settings=ComputingSettings(
                max_cpu_workers=1,
                max_llm_parallel=1,
                max_total_tasks=2,
                resource_check_interval=0.01,
            ),
            resource_manager=AlwaysAvailable(),
        )

    asyncio.run(run_backtest(args, orchestrator_factory=factory))

    assert submitted["estimated_memory_mb"] == 128
    assert submitted["requested_by"] == "backtesting-cli"
