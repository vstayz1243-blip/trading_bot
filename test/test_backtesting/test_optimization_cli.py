import asyncio
import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.cli import build_optimize_parser, main, run_optimization
from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.optimization import (
    OptimizationConfig,
    OptimizationObjective,
    ParameterGrid,
    run_grid_search,
)
from backtesting.reporting import (
    BacktestReportError,
    _canonical_json,
    _checksum,
    load_backtest_report,
    load_optimization_report,
    save_optimization_report,
)
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    save_json_snapshot,
    snapshot_checksum,
)
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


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


def make_snapshot(count: int = 200) -> HistoricalDataSnapshot:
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
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="TEST",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )


GRID = ParameterGrid(
    sma_fast_periods=(3, 5),
    sma_slow_periods=(10, 20),
    rsi_periods=(5, 7),
    rsi_entry_levels=(30.0, 40.0),
    rsi_exit_levels=(60.0,),
)


def save_report(tmp_path, **overrides):
    snapshot = make_snapshot()
    optimization_config = OptimizationConfig()
    backtest_config = BacktestConfig()
    result = run_grid_search(
        snapshot.bars,
        GRID,
        backtest_config=backtest_config,
        optimization_config=optimization_config,
    )
    path = save_optimization_report(
        tmp_path / "optimization.json",
        snapshot=snapshot,
        result=result,
        parameter_grid=GRID,
        optimization_config=optimization_config,
        backtest_config=backtest_config,
        generated_at=datetime(2025, 3, 1, tzinfo=timezone.utc),
        **overrides,
    )
    return path, snapshot, result


def test_optimization_report_round_trips_with_ranking_and_provenance(tmp_path):
    path, snapshot, result = save_report(tmp_path)

    report = load_optimization_report(path)

    assert report["report_type"] == "strategy_optimization"
    assert report["snapshot"]["checksum_sha256"] == snapshot_checksum(snapshot)
    assert report["parameter_grid"]["sma_fast_periods"] == [3, 5]
    assert report["optimization_config"]["objective"] == "sharpe_ratio"
    assert report["split"]["train_bars"] == result.train_bars
    assert [c["rank"] for c in report["candidates"]] == list(
        range(1, len(result.candidates) + 1)
    )
    assert report["candidates"][0]["score"] == result.candidates[0].score
    assert report["best_config"]["sma_fast_period"] == (
        result.best_config.sma_fast_period
    )
    assert report["out_of_sample_result"]["total_trades"] == (
        result.out_of_sample_result.total_trades
    )


def test_optimization_report_detects_tampering(tmp_path):
    path, _, _ = save_report(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["best_config"]["sma_fast_period"] = 99
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(BacktestReportError, match="checksum does not match"):
        load_optimization_report(path)


def test_report_loaders_keep_report_types_apart(tmp_path):
    path, _, _ = save_report(tmp_path)

    # A backtest-report loader only checks integrity, so it can read it...
    assert load_backtest_report(path)["report_type"] == "strategy_optimization"

    # ...but the optimization loader rejects a plain backtest report.
    document = json.loads(path.read_text(encoding="utf-8"))
    document.pop("report_type")
    document.pop("checksum_sha256")
    document["checksum_sha256"] = _checksum(document)
    path.write_text(_canonical_json(document), encoding="utf-8")

    with pytest.raises(BacktestReportError, match="report type"):
        load_optimization_report(path)


def test_optimize_cli_runs_grid_search_and_writes_verified_report(tmp_path):
    snapshot = make_snapshot()
    snapshot_path = save_json_snapshot(snapshot, tmp_path / "test.json")
    report_path = tmp_path / "reports" / "optimization.json"
    args = build_optimize_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(report_path),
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
            "--objective",
            "total_return_pct",
            "--train-fraction",
            "0.6",
            "--timeout",
            "60",
        ]
    )

    written = asyncio.run(
        run_optimization(args, orchestrator_factory=make_orchestrator)
    )

    report = load_optimization_report(written)
    expected = run_grid_search(
        snapshot.bars,
        GRID,
        optimization_config=OptimizationConfig(
            objective=OptimizationObjective.TOTAL_RETURN,
            train_fraction=0.6,
        ),
    )
    assert written == report_path
    assert report["optimization_config"]["train_fraction"] == 0.6
    assert len(report["candidates"]) == len(expected.candidates)
    assert report["best_config"]["sma_fast_period"] == (
        expected.best_config.sma_fast_period
    )
    assert report["best_config"]["rsi_period"] == expected.best_config.rsi_period


def test_optimize_cli_rejects_invalid_timeout(tmp_path):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "test.json")
    args = build_optimize_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "out.json"),
            "--sma-fast-periods",
            "3",
            "--sma-slow-periods",
            "10",
            "--timeout",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="timeout"):
        asyncio.run(
            run_optimization(args, orchestrator_factory=make_orchestrator)
        )


def test_optimize_cli_reports_malformed_lists_as_usage_errors(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "optimize",
                "--snapshot",
                str(tmp_path / "missing.json"),
                "--report",
                str(tmp_path / "out.json"),
                "--sma-fast-periods",
                "5,abc",
            ]
        )

    assert exit_info.value.code == 2
    assert "comma-separated integers" in capsys.readouterr().err


def test_optimize_cli_reports_invalid_grid_as_usage_error(tmp_path, capsys):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "test.json")

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "optimize",
                "--snapshot",
                str(snapshot_path),
                "--report",
                str(tmp_path / "out.json"),
                "--sma-fast-periods",
                "50",
                "--sma-slow-periods",
                "10",
            ]
        )

    assert exit_info.value.code == 2
    assert "no valid strategy" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()
