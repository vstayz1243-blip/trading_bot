from __future__ import annotations

import argparse
import logging
import asyncio
import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from backtesting.taxes import GERMAN_ALLOWANCE, GERMAN_TAX_RATE, TaxConfig
from backtesting.models import (
    AnyStrategyConfig,
    BacktestConfig,
    OHLCVBar,
    StrategyConfig,
    TrendStrategyConfig,
)
from backtesting.optimization import (
    OptimizationConfig,
    AnyParameterGrid,
    OptimizationObjective,
    ParameterGrid,
    TrendParameterGrid,
)
from backtesting.reporting import (
    REPORT_SELECTIONS,
    save_strategy_comparison_report,
    load_report,
    save_backtest_report,
    strategy_config_from_report,
    save_optimization_report,
    save_portfolio_report,
    save_signal_report,
    save_walk_forward_report,
)
from backtesting.momentum import ABSOLUTE_FILTERS
from backtesting.portfolio import PortfolioConfig
from backtesting.service import BacktestService
from backtesting.signals import STALE_AFTER_DAYS, build_signal_report
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    load_csv_snapshot,
    load_json_snapshot,
    save_csv_snapshot,
    save_json_snapshot,
)
from backtesting.walk_forward import WalkForwardConfig
from backtesting.strategies import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    STRATEGY_NAMES,
)
from computing.models import TaskStatus
from computing.orchestrator import ComputingOrchestrator


# Extra time to wait for the result after the CPU task timeout, so the
# task's own TaskTimeoutError is reported instead of a generic wait timeout.
RESULT_WAIT_GRACE_SECONDS = 5.0
CAPTURE_COMMAND = "capture"
CAPTURE_SOURCE = "yahoo_finance"
OPTIMIZE_COMMAND = "optimize"
STRATEGY_CHOICES = STRATEGY_NAMES
COMPARE_COMMAND = "compare"
STRATEGIES_COMMAND = "strategies"
# Print a hint when a task has not started after this many seconds.
RESOURCE_WAIT_HINT_SECONDS = 10.0
WALK_FORWARD_COMMAND = "walk-forward"
PORTFOLIO_COMMAND = "portfolio"
SIGNALS_COMMAND = "signals"
CONVERT_COMMAND = "convert-currency"
BOOTSTRAP_COMMAND = "bootstrap"
REBALANCE_COMMAND = "rebalance"
REFRESH_COMMAND = "refresh"
SUMMARY_COMMAND = "summary"
RECONCILE_COMMAND = "reconcile"
SUMMARY_DATE_PLACEHOLDER = "{date}"
MOMENTUM_COMMAND = "momentum"
MAX_MOMENTUM_CONFIGS = 12


class HistoricalDataProvider(Protocol):
    def fetch(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> list[OHLCVBar]: ...


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a local backtest from a verified historical snapshot."
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        type=Path,
        help="Input .json snapshot or .csv snapshot with metadata sidecar.",
    )
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Output path for the verified JSON backtest report.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    _add_strategy_arguments(parser)
    _add_memory_argument(parser)
    _add_risk_arguments(parser)
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help=(
            "Maximum seconds the backtest may run. The CPU task is failed "
            "and its worker processes are terminated when it is exceeded."
        ),
    )
    return parser


def _add_strategy_arguments(parser: argparse.ArgumentParser) -> None:
    """Options that select one strategy configuration (see _strategy_config)."""
    parser.add_argument("--sma-fast-period", type=int, default=20)
    parser.add_argument("--sma-slow-period", type=int, default=50)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--rsi-entry-level", type=float, default=30.0)
    parser.add_argument("--rsi-exit-level", type=float, default=70.0)
    parser.add_argument(
        "--strategy",
        choices=STRATEGY_CHOICES,
        default="sma_rsi",
        help="sma_rsi (default) or the sma_crossover trend follower.",
    )
    parser.add_argument("--trend-fast-period", type=int, default=50)
    parser.add_argument("--trend-slow-period", type=int, default=200)
    parser.add_argument(
        "--strategy-from-report",
        type=Path,
        help=(
            "Take the strategy and its parameters from a verified backtest, "
            "optimization or walk-forward report instead of the options "
            "above."
        ),
    )
    parser.add_argument(
        "--report-selection",
        choices=REPORT_SELECTIONS,
        default="latest",
        help=(
            "For walk-forward reports: the most recent window's choice "
            "(default) or the most often chosen configuration."
        ),
    )
    parser.add_argument(
        "--report-strategy",
        choices=STRATEGY_CHOICES,
        help=(
            "For comparison reports: which strategy's configuration to use "
            "(default: the top-ranked one)."
        ),
    )


def load_snapshot(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json_snapshot(path)
    if suffix == ".csv":
        return load_csv_snapshot(path)
    raise ValueError("snapshot must use a .json or .csv extension.")


def _strategy_config(
    args: argparse.Namespace,
) -> AnyStrategyConfig:
    report_path = getattr(args, "strategy_from_report", None)
    if report_path is not None:
        return strategy_config_from_report(
            load_report(report_path),
            selection=args.report_selection,
            strategy=getattr(args, "report_strategy", None),
        )
    if getattr(args, "strategy", "sma_rsi") == "sma_crossover":
        return TrendStrategyConfig(
            fast_period=args.trend_fast_period,
            slow_period=args.trend_slow_period,
        )
    return StrategyConfig(
        sma_fast_period=args.sma_fast_period,
        sma_slow_period=args.sma_slow_period,
        rsi_period=args.rsi_period,
        rsi_entry_level=args.rsi_entry_level,
        rsi_exit_level=args.rsi_exit_level,
    )


async def run_backtest(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
) -> Path:
    """Run a verified local snapshot through the CPU backtesting pipeline."""
    snapshot = load_snapshot(args.snapshot)
    strategy_config = _strategy_config(args)
    backtest_config = _backtest_config(args)
    _validate_timeout(args.timeout)

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        task = await service.submit_snapshot(
            snapshot,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
            metadata=_task_metadata(args),
        )
        result = await _wait_with_resource_hint(
            orchestrator,
            [task.task_id],
            service.wait_for_result(
                task.task_id,
                timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
            ),
        )
        return save_backtest_report(
            args.report,
            snapshot=snapshot,
            result=result,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
        )
    finally:
        await orchestrator.shutdown()


def _add_memory_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--estimated-memory-mb",
        type=int,
        help=(
            "Memory reservation for the CPU task. Defaults to the heavy-task "
            "budget (HEAVY_CPU_TASK_MEMORY_MB, 2048). Backtests and grid "
            "searches on daily data typically need well under 256."
        ),
    )


def _add_risk_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        "live-like risk limits",
        "Optional. Without them the backtest invests all capital and uses "
        "no stop-loss.",
    )
    group.add_argument(
        "--max-order-value",
        type=float,
        help="Maximum entry order value (price x quantity, fees excluded).",
    )
    group.add_argument(
        "--max-position-value",
        type=float,
        help="Maximum position value after an entry.",
    )
    group.add_argument(
        "--stop-loss-pct",
        type=float,
        help="Stop-loss distance below the entry fill, e.g. 0.05 for 5%%.",
    )
    group.add_argument(
        "--cash-rate",
        type=float,
        default=0.0,
        help=(
            "Annual interest on uninvested cash, e.g. 0.02 for 2%% p.a. "
            "(default: 0)."
        ),
    )
    group.add_argument(
        "--live-risk-limits",
        action="store_true",
        help=(
            "Use the bot's configured RISK_LIMITS for any order or position "
            "limit not given explicitly. The limits are only read."
        ),
    )


def _backtest_config(args: argparse.Namespace) -> BacktestConfig:
    max_order_value = args.max_order_value
    max_position_value = args.max_position_value
    if args.live_risk_limits:
        from config.risk_limits import RISK_LIMITS

        if max_order_value is None:
            max_order_value = RISK_LIMITS.max_order_value
        if max_position_value is None:
            max_position_value = RISK_LIMITS.max_position_value

    return BacktestConfig(
        initial_capital=args.initial_capital,
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
        max_order_value=max_order_value,
        max_position_value=max_position_value,
        stop_loss_pct=args.stop_loss_pct,
        cash_rate=args.cash_rate,
    )


def _int_list(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc


def _float_list(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated numbers, got {value!r}"
        ) from exc


def _validate_timeout(timeout: object) -> None:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be positive and finite.")


def _add_grid_arguments(
    parser: argparse.ArgumentParser,
    report: str,
    single_strategy: bool = True,
) -> None:
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help=f"Output path for the verified JSON {report} report.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    parser.add_argument("--sma-fast-periods", type=_int_list, default=(10, 20))
    parser.add_argument("--sma-slow-periods", type=_int_list, default=(50,))
    parser.add_argument("--rsi-periods", type=_int_list, default=(14,))
    parser.add_argument("--rsi-entry-levels", type=_float_list, default=(30.0,))
    parser.add_argument("--rsi-exit-levels", type=_float_list, default=(70.0,))
    parser.add_argument(
        "--objective",
        choices=[objective.value for objective in OptimizationObjective],
        default=OptimizationObjective.SHARPE_RATIO.value,
    )
    parser.add_argument("--min-train-trades", type=int, default=1)
    if single_strategy:
        parser.add_argument(
            "--strategy",
            choices=STRATEGY_CHOICES,
            default=DEFAULT_STRATEGY,
            help=(
                "sma_rsi (default, uses the --sma-*/--rsi-* lists) or the "
                "sma_crossover trend follower (uses --trend-*-periods)."
            ),
        )
    parser.add_argument("--trend-fast-periods", type=_int_list, default=(20, 50))
    parser.add_argument("--trend-slow-periods", type=_int_list, default=(100, 200))
    _add_memory_argument(parser)
    _add_risk_arguments(parser)


def _parameter_grid(
    args: argparse.Namespace,
    strategy: str | None = None,
) -> AnyParameterGrid:
    if (strategy or args.strategy) == "sma_crossover":
        return TrendParameterGrid(
            fast_periods=tuple(args.trend_fast_periods),
            slow_periods=tuple(args.trend_slow_periods),
        )
    return ParameterGrid(
        sma_fast_periods=tuple(args.sma_fast_periods),
        sma_slow_periods=tuple(args.sma_slow_periods),
        rsi_periods=tuple(args.rsi_periods),
        rsi_entry_levels=tuple(args.rsi_entry_levels),
        rsi_exit_levels=tuple(args.rsi_exit_levels),
    )


def _task_metadata(args: argparse.Namespace) -> dict[str, object]:
    metadata: dict[str, object] = {
        "requested_by": "backtesting-cli",
        "timeout_seconds": args.timeout,
    }
    estimate = getattr(args, "estimated_memory_mb", None)
    if estimate is not None:
        if isinstance(estimate, bool) or not isinstance(estimate, int) or estimate < 1:
            raise ValueError("estimated_memory_mb must be a positive integer.")
        metadata["estimated_memory_mb"] = estimate
    return metadata


async def _wait_with_resource_hint(
    orchestrator: ComputingOrchestrator,
    task_ids: Sequence[object],
    waiter,
    hint_after: float = RESOURCE_WAIT_HINT_SECONDS,
):
    """Await ``waiter`` and say once if a task is still waiting to start.

    The scheduler only starts a task when the resource limits allow it, for
    example when enough memory is free for its reservation. Without a hint a
    blocked run looks like it hangs until its timeout.
    """

    async def hint() -> None:
        await asyncio.sleep(hint_after)
        waiting = [
            task_id
            for task_id in task_ids
            if orchestrator.get_task_status(task_id)
            in (TaskStatus.PENDING, TaskStatus.QUEUED)
        ]
        if waiting:
            print(
                f"{len(waiting)} task(s) waiting for free resources (memory or "
                "CPU limits of the computing core). Free memory, or pass a "
                "smaller --estimated-memory-mb; the run continues until "
                "--timeout.",
                file=sys.stderr,
                flush=True,
            )

    hint_task = asyncio.create_task(hint())
    try:
        return await waiter
    finally:
        hint_task.cancel()


def build_optimize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli optimize",
        description=(
            "Grid-search strategy parameters on a verified local snapshot, "
            "rank them on the training segment and test the best one on the "
            "later, unseen test segment."
        ),
    )
    _add_grid_arguments(parser, "optimization")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help=(
            "Maximum seconds the grid search may run. The CPU task is failed "
            "and its worker processes are terminated when it is exceeded."
        ),
    )
    return parser


async def run_optimization(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
) -> Path:
    """Run a grid search on a verified snapshot and save a verified report."""
    snapshot = load_snapshot(args.snapshot)
    parameter_grid = _parameter_grid(args)
    optimization_config = OptimizationConfig(
        objective=OptimizationObjective(args.objective),
        train_fraction=args.train_fraction,
        min_train_trades=args.min_train_trades,
    )
    backtest_config = _backtest_config(args)
    _validate_timeout(args.timeout)

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        task = await service.submit_snapshot_optimization(
            snapshot,
            parameter_grid,
            backtest_config=backtest_config,
            optimization_config=optimization_config,
            metadata=_task_metadata(args),
        )
        result = await _wait_with_resource_hint(
            orchestrator,
            [task.task_id],
            service.wait_for_optimization_result(
                task.task_id,
                timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
            ),
        )
        return save_optimization_report(
            args.report,
            snapshot=snapshot,
            result=result,
            parameter_grid=parameter_grid,
            optimization_config=optimization_config,
            backtest_config=backtest_config,
        )
    finally:
        await orchestrator.shutdown()


def build_walk_forward_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli walk-forward",
        description=(
            "Walk-forward optimization on a verified local snapshot: rank the "
            "grid on each training window, test the best candidate on the "
            "following window and compare the chained out-of-sample result "
            "with buy-and-hold."
        ),
    )
    _add_grid_arguments(parser, "walk-forward")
    _add_walk_forward_arguments(parser)
    return parser


def _add_walk_forward_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--train-bars",
        type=int,
        default=252,
        help="Bars per training window.",
    )
    parser.add_argument(
        "--test-bars",
        type=int,
        default=63,
        help="Bars per test window; windows advance by this amount.",
    )
    parser.add_argument(
        "--anchored",
        action="store_true",
        help="Grow the training window from the first bar instead of rolling it.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1_800.0,
        help=(
            "Maximum seconds the walk-forward run may take. The CPU task is "
            "failed and its worker processes are terminated when exceeded."
        ),
    )


def _walk_forward_config(args: argparse.Namespace) -> WalkForwardConfig:
    return WalkForwardConfig(
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        anchored=args.anchored,
        objective=OptimizationObjective(args.objective),
        min_train_trades=args.min_train_trades,
    )


async def run_walk_forward_cli(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
) -> Path:
    """Run a walk-forward optimization and save a verified report."""
    snapshot = load_snapshot(args.snapshot)
    parameter_grid = _parameter_grid(args)
    walk_forward_config = _walk_forward_config(args)
    backtest_config = _backtest_config(args)
    _validate_timeout(args.timeout)

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        task = await service.submit_snapshot_walk_forward(
            snapshot,
            parameter_grid,
            backtest_config=backtest_config,
            walk_forward_config=walk_forward_config,
            metadata=_task_metadata(args),
        )
        result = await _wait_with_resource_hint(
            orchestrator,
            [task.task_id],
            service.wait_for_walk_forward_result(
                task.task_id,
                timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
            ),
        )
        return save_walk_forward_report(
            args.report,
            snapshot=snapshot,
            result=result,
            parameter_grid=parameter_grid,
            walk_forward_config=walk_forward_config,
            backtest_config=backtest_config,
        )
    finally:
        await orchestrator.shutdown()


def _strategy_list(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if not names:
        raise argparse.ArgumentTypeError("expected at least one strategy name")
    for name in names:
        if name not in STRATEGIES:
            raise argparse.ArgumentTypeError(
                f"unknown strategy {name!r}; choose from {', '.join(STRATEGIES)}"
            )
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("strategy names must be unique")
    return names


def build_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli compare",
        description=(
            "Walk-forward several strategies on the same verified snapshot, "
            "with identical windows, costs and limits, and compare their "
            "out-of-sample results with each other and with buy-and-hold."
        ),
    )
    _add_grid_arguments(parser, "strategy comparison", single_strategy=False)
    parser.add_argument(
        "--strategies",
        type=_strategy_list,
        default=STRATEGY_NAMES,
        help=f"Comma-separated strategies (default: {','.join(STRATEGY_NAMES)}).",
    )
    _add_walk_forward_arguments(parser)
    return parser


async def run_comparison(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
):
    """Walk-forward each strategy and save a verified comparison report."""
    snapshot = load_snapshot(args.snapshot)
    grids = {name: _parameter_grid(args, name) for name in args.strategies}
    walk_forward_config = _walk_forward_config(args)
    backtest_config = _backtest_config(args)
    _validate_timeout(args.timeout)
    metadata = _task_metadata(args)

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        tasks = {
            name: await service.submit_snapshot_walk_forward(
                snapshot,
                grid,
                backtest_config=backtest_config,
                walk_forward_config=walk_forward_config,
                metadata={**metadata, "strategy": name},
            )
            for name, grid in grids.items()
        }

        async def collect():
            return {
                name: await service.wait_for_walk_forward_result(
                    task.task_id,
                    timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
                )
                for name, task in tasks.items()
            }

        results = await _wait_with_resource_hint(
            orchestrator,
            [task.task_id for task in tasks.values()],
            collect(),
        )
        path = save_strategy_comparison_report(
            args.report,
            snapshot=snapshot,
            results=results,
            parameter_grids=grids,
            walk_forward_config=walk_forward_config,
            backtest_config=backtest_config,
        )
        return path, results
    finally:
        await orchestrator.shutdown()


def format_comparison(results) -> str:
    """A plain-text table of out-of-sample results per strategy."""
    lines = [
        f"{'strategy':<16}{'return %':>10}{'max DD %':>10}{'sharpe':>8}"
        f"{'trades':>8}{'configs':>9}"
    ]
    benchmark = None
    for name, result in results.items():
        summary = result.summary
        benchmark = result.benchmark
        lines.append(
            f"{name:<16}{summary.total_return_pct:>10.2f}"
            f"{summary.max_drawdown_pct:>10.2f}{summary.sharpe_ratio:>8.2f}"
            f"{summary.total_trades:>8}{result.stability.distinct_configs:>9}"
        )
    if benchmark is not None:
        lines.append(
            f"{'buy_and_hold':<16}{benchmark.total_return_pct:>10.2f}"
            f"{benchmark.max_drawdown_pct:>10.2f}{benchmark.sharpe_ratio:>8.2f}"
            f"{'-':>8}{'-':>9}"
        )
    return "\n".join(lines)


def format_strategies() -> str:
    lines = []
    for spec in STRATEGIES.values():
        default = spec.config_type()
        parameters = ", ".join(
            f"{name}={getattr(default, name)}"
            for name in default.__dataclass_fields__
        )
        marker = " (default)" if spec.name == DEFAULT_STRATEGY else ""
        lines.append(f"{spec.name}{marker}: {spec.description}")
        lines.append(f"  defaults: {parameters}")
    return "\n".join(lines)


def _path_list(value: str) -> tuple[Path, ...]:
    paths = tuple(Path(item.strip()) for item in value.split(",") if item.strip())
    if not paths:
        raise argparse.ArgumentTypeError("expected at least one snapshot path")
    return paths


def _weights(value: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in value.split(","):
        asset, separator, weight = item.partition("=")
        if not separator or not asset.strip():
            raise argparse.ArgumentTypeError(
                f"expected ASSET=WEIGHT pairs, got {item!r}"
            )
        try:
            weights[asset.strip().upper()] = float(weight)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"weight of {asset.strip()} is not a number: {weight!r}"
            ) from exc
    return weights


def _signal_snapshot_paths(value: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in value.split(","):
        asset, separator, path = item.partition("=")
        if not separator or not asset.strip() or not path.strip():
            raise argparse.ArgumentTypeError(
                f"expected ASSET=SNAPSHOT pairs, got {item!r}"
            )
        paths[asset.strip().upper()] = Path(path.strip())
    return paths


def _add_signal_snapshot_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--signal-snapshots",
        type=_signal_snapshot_paths,
        help=(
            "Compute an asset's signals from another snapshot, as "
            "ASSET=PATH pairs, e.g. IUSA.DE=data/backtests/long/spy-1d.json. "
            "The proxy's bar of the same date or earlier decides."
        ),
    )


def _load_signal_snapshots(args: argparse.Namespace, assets) -> dict:
    paths = getattr(args, "signal_snapshots", None) or {}
    unknown = set(paths) - set(assets)
    if unknown:
        raise ValueError(
            f"--signal-snapshots names assets outside the portfolio: {sorted(unknown)}."
        )
    return {asset: load_snapshot(path) for asset, path in paths.items()}


def build_portfolio_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli portfolio",
        description=(
            "Backtest one strategy on several verified snapshots with a "
            "shared cash account and target weights, and compare it with "
            "the same portfolio always invested."
        ),
    )
    parser.add_argument(
        "--snapshots",
        required=True,
        type=_path_list,
        help="Comma-separated .json/.csv snapshots, one per asset.",
    )
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Output path for the verified JSON portfolio report.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    _add_strategy_arguments(parser)
    parser.set_defaults(strategy="sma_crossover")
    parser.add_argument(
        "--weights",
        type=_weights,
        help=(
            "Target weights as TICKER=WEIGHT pairs, e.g. SPY=0.4,TLT=0.3 "
            "(default: equal weights; the rest of 1 stays cash)."
        ),
    )
    parser.add_argument(
        "--rebalance-bars",
        type=int,
        default=21,
        help="Bars between rebalancing held positions; 0 never rebalances.",
    )
    parser.add_argument(
        "--rebalance-tolerance",
        type=float,
        default=0.0,
        help="Skip rebalancing trades below this share of the equity.",
    )
    parser.add_argument(
        "--warmup-bars",
        type=int,
        help="Bars that only feed the indicators (default: strategy lookback).",
    )
    parser.add_argument(
        "--always-invested",
        action="store_true",
        help=(
            "Use the always-invested portfolio with --stop-loss-pct as the "
            "strategy instead of the strategy's signals (to test stops)."
        ),
    )
    parser.add_argument(
        "--trailing-stop",
        action="store_true",
        help="Let the stop follow the highest close since entry.",
    )
    parser.add_argument(
        "--stop-cooldown-bars",
        type=int,
        default=0,
        help="Bars to wait after a stop before buying the asset again.",
    )
    parser.add_argument(
        "--contribution",
        type=float,
        default=0.0,
        help="Cash added every --contribution-bars bars (savings plan).",
    )
    parser.add_argument("--contribution-bars", type=int, default=21)
    parser.add_argument(
        "--no-rebalance-sells",
        action="store_true",
        help="Rebalance only by buying with cash; never sell to rebalance.",
    )
    _add_signal_snapshot_argument(parser)
    _add_tax_arguments(parser)
    _add_memory_argument(parser)
    _add_risk_arguments(parser)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def _exemptions(value: str) -> dict[str, float]:
    shares: dict[str, float] = {}
    for item in value.split(","):
        asset, separator, share = item.partition("=")
        if not separator or not asset.strip():
            raise argparse.ArgumentTypeError(f"expected ASSET=SHARE pairs, got {item!r}")
        try:
            shares[asset.strip().upper()] = float(share)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"exemption of {asset.strip()} is not a number: {share!r}"
            ) from exc
    return shares


def _add_tax_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        "German capital gains tax (a model, not tax advice)"
    )
    group.add_argument(
        "--tax",
        action="store_true",
        help=(
            "Withhold tax on realised gains and cash interest in strategy and "
            "benchmark: FIFO, loss pot, yearly allowance, partial exemption."
        ),
    )
    group.add_argument("--tax-rate", type=float, default=GERMAN_TAX_RATE)
    group.add_argument(
        "--tax-allowance",
        type=float,
        default=GERMAN_ALLOWANCE,
        help="Tax-free income per calendar year (Sparerpauschbetrag).",
    )
    group.add_argument(
        "--tax-exemption",
        type=float,
        default=0.0,
        help="Partial exemption for assets not in --tax-exemptions (0.3 for equity ETFs).",
    )
    group.add_argument(
        "--tax-exemptions",
        type=_exemptions,
        default={},
        help="Per-asset partial exemptions, e.g. SPY-EUR=0.3,TLT-EUR=0.",
    )
    group.add_argument(
        "--tax-no-vorabpauschale",
        action="store_true",
        help="Do not charge the yearly Vorabpauschale on fund positions.",
    )
    group.add_argument(
        "--tax-non-funds",
        type=lambda value: frozenset(
            item.strip().upper() for item in value.split(",") if item.strip()
        ),
        default=frozenset(),
        help="Assets that are not funds (no Vorabpauschale), e.g. gold ETCs.",
    )


def _tax_config(args: argparse.Namespace) -> TaxConfig | None:
    if not getattr(args, "tax", False):
        return None
    return TaxConfig(
        rate=args.tax_rate,
        allowance=args.tax_allowance,
        default_exemption=args.tax_exemption,
        exemptions=args.tax_exemptions,
        vorabpauschale=not args.tax_no_vorabpauschale,
        non_funds=args.tax_non_funds,
    )


def _portfolio_config(args: argparse.Namespace) -> PortfolioConfig:
    return PortfolioConfig(
        weights=args.weights,
        rebalance_bars=args.rebalance_bars or None,
        rebalance_tolerance=args.rebalance_tolerance,
        warmup_bars=args.warmup_bars,
        trailing_stop=getattr(args, "trailing_stop", False),
        stop_cooldown_bars=getattr(args, "stop_cooldown_bars", 0),
        contribution=getattr(args, "contribution", 0.0),
        contribution_bars=getattr(args, "contribution_bars", 21),
        rebalance_sells=not getattr(args, "no_rebalance_sells", False),
    )


async def run_portfolio_cli(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
):
    """Run a portfolio backtest through the CPU pipeline and save its report."""
    snapshots = {}
    for path in args.snapshots:
        snapshot = load_snapshot(path)
        asset = snapshot.metadata.ticker.upper()
        if asset in snapshots:
            raise ValueError(f"Two snapshots are for {asset}.")
        snapshots[asset] = snapshot
    signal_snapshots = _load_signal_snapshots(args, snapshots)
    strategy_config = _strategy_config(args)
    portfolio_config = _portfolio_config(args)
    backtest_config = _backtest_config(args)
    tax_config = _tax_config(args)
    unknown = (
        (set(tax_config.exemptions) | tax_config.non_funds) - set(snapshots)
        if tax_config
        else set()
    )
    if unknown:
        raise ValueError(
            f"--tax-exemptions or --tax-non-funds name unknown assets: {sorted(unknown)}."
        )
    _validate_timeout(args.timeout)

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        task = await service.submit_portfolio_snapshots(
            snapshots,
            strategy_config,
            portfolio_config=portfolio_config,
            backtest_config=backtest_config,
            metadata=_task_metadata(args),
            signal_snapshots=signal_snapshots,
            tax_config=tax_config,
            always_invested=args.always_invested,
        )
        result = await _wait_with_resource_hint(
            orchestrator,
            [task.task_id],
            service.wait_for_portfolio_result(
                task.task_id,
                timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
            ),
        )
        path = save_portfolio_report(
            args.report,
            snapshots=snapshots,
            result=result,
            strategy_config=strategy_config,
            portfolio_config=portfolio_config,
            backtest_config=backtest_config,
            signal_snapshots=signal_snapshots,
            tax_config=tax_config,
            always_invested=args.always_invested,
        )
        return path, result
    finally:
        await orchestrator.shutdown()


def format_portfolio(result) -> str:
    """A plain-text table of the portfolio and its always-invested benchmark."""
    lines = [
        f"{len(result.assets)} assets, {result.start.date()} to "
        f"{result.end.date()} ({result.bars} bars)"
        + (
            f"; signals from proxies for {', '.join(result.proxied_assets)}"
            if result.proxied_assets
            else ""
        ),
        f"{'portfolio':16s} {'return %':>9s} {'p.a. %':>7s} {'max DD %':>9s} "
        f"{'sharpe':>7s} {'exposure %':>11s} {'fills':>6s}",
    ]
    for name, run in (("strategy", result.strategy), ("always_invested", result.benchmark)):
        lines.append(
            f"{name:16s} {run.total_return_pct:9.2f} {run.annual_return_pct:7.2f} "
            f"{run.max_drawdown_pct:9.2f} {run.sharpe_ratio:7.2f} "
            f"{run.average_exposure_pct:11.1f} {len(run.fills):6d}"
        )
    if result.strategy.after_tax_annual_return_pct is not None:
        lines.append(
            f"{'after tax':16s} {'taxes paid':>12s} {'tax on sale':>12s} "
            f"{'net final':>12s} {'net p.a. %':>11s}"
        )
        for name, run in (
            ("strategy", result.strategy),
            ("always_invested", result.benchmark),
        ):
            lines.append(
                f"{name:16s} {run.taxes_paid:12,.2f} {run.liquidation_tax:12,.2f} "
                f"{run.after_tax_final_capital:12,.2f} "
                f"{run.after_tax_annual_return_pct:11.2f}"
            )
        lines.append(
            "Taxes paid are already out of the equity curve; 'tax on sale' is "
            "what selling everything at the last close would add."
        )
    if result.strategy.contributed > 0:
        for name, run in (
            ("strategy", result.strategy),
            ("always_invested", result.benchmark),
        ):
            mwr = run.money_weighted_return_pct
            lines.append(
                f"{name}: contributed {run.contributed:,.2f}, money-weighted "
                f"return {'n/a' if mwr is None else f'{mwr:.2f} % p.a.'}"
            )
        lines.append(
            "With contributions compare the money-weighted return; the other "
            "figures include the inflows."
        )
    return "\n".join(lines)


def _holdings(value: str) -> dict[str, float]:
    holdings: dict[str, float] = {}
    for item in value.split(","):
        asset, separator, quantity = item.partition("=")
        if not separator or not asset.strip():
            raise argparse.ArgumentTypeError(
                f"expected ASSET=QUANTITY pairs, got {item!r}"
            )
        try:
            holdings[asset.strip().upper()] = float(quantity)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"quantity of {asset.strip()} is not a number: {quantity!r}"
            ) from exc
    return holdings


def build_signals_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli signals",
        description=(
            "Show what the portfolio strategy would hold at the next open, "
            "from verified snapshots. Read-only: no broker is contacted and "
            "no order is submitted."
        ),
    )
    parser.add_argument(
        "--snapshots",
        required=True,
        type=_path_list,
        help="Comma-separated .json/.csv snapshots, one per asset.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional output path for a verified JSON signal report.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    _add_strategy_arguments(parser)
    parser.set_defaults(strategy="sma_crossover")
    parser.add_argument(
        "--weights",
        type=_weights,
        help="Target weights as TICKER=WEIGHT pairs (default: equal weights).",
    )
    parser.add_argument(
        "--rebalance-tolerance",
        type=float,
        default=0.0,
        help="Skip rebalancing orders below this share of the equity.",
    )
    parser.add_argument(
        "--holdings",
        type=_holdings,
        help=(
            "Current quantities as TICKER=QUANTITY pairs, typed in by hand; "
            "with --cash, estimates the orders that reach the targets."
        ),
    )
    parser.add_argument("--cash", type=float, help="Current cash, with --holdings.")
    _add_signal_snapshot_argument(parser)
    _add_risk_arguments(parser)
    return parser


def run_signals_cli(args: argparse.Namespace):
    """Build the read-only signal report and optionally save it."""
    snapshots = {}
    for path in args.snapshots:
        snapshot = load_snapshot(path)
        asset = snapshot.metadata.ticker.upper()
        if asset in snapshots:
            raise ValueError(f"Two snapshots are for {asset}.")
        snapshots[asset] = snapshot
    signal_snapshots = _load_signal_snapshots(args, snapshots)
    strategy_config = _strategy_config(args)
    portfolio_config = PortfolioConfig(
        weights=args.weights,
        rebalance_tolerance=args.rebalance_tolerance,
    )
    backtest_config = _backtest_config(args)
    holdings = args.holdings
    if holdings is None and args.cash is not None:
        holdings = {}
    report = build_signal_report(
        {asset: snapshot.bars for asset, snapshot in snapshots.items()},
        strategy_config,
        portfolio_config,
        backtest_config,
        holdings=holdings,
        cash=args.cash if holdings is not None else None,
        signal_bars={
            asset: snapshot.bars for asset, snapshot in signal_snapshots.items()
        },
    )
    path = None
    if args.report is not None:
        path = save_signal_report(
            args.report,
            snapshots=snapshots,
            report=report,
            strategy_config=strategy_config,
            portfolio_config=portfolio_config,
            backtest_config=backtest_config,
            signal_snapshots=signal_snapshots,
        )
    return path, report


def format_signals(report) -> str:
    """A plain-text view of the signal report."""
    lines = [
        f"Signals as of {report.as_of.date()} ({report.strategy_name}); "
        "act at the next open.",
    ]
    if report.stale:
        lines.append(
            "WARNING: the data is older than a few days; capture fresh "
            "snapshots before relying on it."
        )
    if report.misaligned_assets:
        lines.append(
            "WARNING: these snapshots end later than the common date: "
            + ", ".join(report.misaligned_assets)
        )
    indicator_names = sorted(
        {name for signal in report.signals for name in signal.indicators} - {"close"}
    )
    header = f"{'asset':8s} {'state':9s} {'since':11s} {'close':>10s} " + " ".join(
        f"{name:>10s}" for name in indicator_names
    ) + f" {'target %':>9s}"
    lines.append(header)
    for signal in report.signals:
        values = " ".join(
            f"{value:10.2f}" if value is not None else f"{'-':>10s}"
            for value in (signal.indicators.get(name) for name in indicator_names)
        )
        since = signal.state_since.date().isoformat() if signal.state_since else "-"
        if signal.state_since_is_lower_bound:
            since = "<" + since
        lines.append(
            f"{signal.asset:8s} "
            f"{('invested' if signal.invested else 'cash') + ('*' if signal.proxied else ''):9s} "
            f"{since:11s} {signal.last_close:10.2f} {values} "
            f"{signal.target_weight * 100:9.1f}"
        )
    if any(signal.proxied for signal in report.signals):
        lines.append(
            "*: state, date and indicators come from the asset's signal snapshot."
        )
    if any(signal.state_since_is_lower_bound for signal in report.signals):
        lines.append(
            "<date: the state already held when the data allowed the first "
            "signal; load more history to see when it began."
        )
    lines.append(f"Invested share of the portfolio: {report.invested_weight * 100:.1f} %")
    if report.equity is not None:
        lines.append(f"Estimated equity at the last close: {report.equity:,.2f}")
        if report.orders:
            lines.append("Estimated orders (at the last close, NOT submitted):")
            for order in report.orders:
                stop = (
                    f"  stop ~{order.stop_price:,.2f}"
                    if order.stop_price is not None
                    else ""
                )
                lines.append(
                    f"  {order.side:4s} {order.asset:8s} {order.quantity:12.4f} "
                    f"~{order.estimated_notional:12,.2f}  ({order.reason}){stop}"
                )
        else:
            lines.append("No orders needed.")
        if report.awaiting_buy:
            lines.append(
                "Waiting for a new BUY signal after a stop (not held, no entry): "
                + ", ".join(report.awaiting_buy)
            )
    lines.append("Read-only report: nothing was sent to a broker.")
    return "\n".join(lines)


def build_rebalance_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli rebalance",
        description=(
            "Plan the rebalancing of an always-invested portfolio from "
            "holdings typed into a JSON file and the last common close of "
            "verified snapshots. Read-only: no broker is contacted and no "
            "order is submitted."
        ),
    )
    parser.add_argument(
        "--snapshots",
        required=True,
        type=_path_list,
        help="Comma-separated .json/.csv snapshots, one per asset.",
    )
    parser.add_argument(
        "--holdings-file",
        type=Path,
        required=True,
        help=(
            'JSON: {"cash": 0, "last_rebalance": "2025-12-15", '
            '"allowance_used": 0, "loss_pot": 0, "lots": {"SPY-EUR": '
            '[{"quantity": 10, "unit_cost": 450.0, "bought": "2023-02-01"}]}}'
        ),
    )
    parser.add_argument(
        "--weights",
        type=_weights,
        help="Target weights as TICKER=WEIGHT pairs (default: equal weights).",
    )
    parser.add_argument(
        "--band",
        type=float,
        default=0.03,
        help="Only trade assets that deviate more than this share of the equity.",
    )
    parser.add_argument(
        "--every-days",
        type=int,
        default=365,
        help="Days between rebalances (0: whenever an asset leaves the band).",
    )
    parser.add_argument(
        "--no-sells",
        action="store_true",
        help="Only use cash to buy underweight assets; sell nothing.",
    )
    _add_contribution_arguments(parser)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    _add_tax_arguments(parser)
    parser.add_argument("--report", type=Path, help="Optional output path.")
    return parser


def load_holdings(path: Path):
    """Read holdings typed in by hand; see ``build_rebalance_parser``."""
    from backtesting.rebalance import load_holdings_file

    return load_holdings_file(path)


def run_rebalance_cli(args: argparse.Namespace):
    """Return (report path or None, plan)."""
    from backtesting.rebalance import RebalanceRule, build_rebalance_plan
    from backtesting.reporting import save_rebalance_report

    snapshots = {}
    for path in args.snapshots:
        snapshot = load_snapshot(path)
        asset = snapshot.metadata.ticker.upper()
        if asset in snapshots:
            raise ValueError(f"Two snapshots are for {asset}.")
        snapshots[asset] = snapshot
    holdings = load_holdings(args.holdings_file)
    weights = PortfolioConfig(weights=args.weights).target_weights(tuple(snapshots))
    backtest_config = BacktestConfig(
        fee_rate=args.fee_rate, slippage_rate=args.slippage_rate
    )
    tax_config = _tax_config(args)
    plan = build_rebalance_plan(
        {asset: snapshot.bars for asset, snapshot in snapshots.items()},
        holdings,
        weights,
        RebalanceRule(band=args.band, every_days=args.every_days, sells=not args.no_sells),
        backtest_config,
        tax_config,
        contribution=args.contribution,
        invest_cash=args.invest_cash,
    )
    path = None
    if args.report is not None:
        path = save_rebalance_report(
            args.report,
            snapshots=snapshots,
            plan=plan,
            holdings=holdings,
            weights=weights,
            backtest_config=backtest_config,
            tax_config=tax_config,
        )
    return path, plan


def _add_contribution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--contribution",
        "--deposit",
        dest="contribution",
        type=float,
        default=0.0,
        help=(
            "A one-off deposit (savings plan) added to the cash; it buys the "
            "underweight assets even when the rebalancing is not due. Only "
            "planned: no money is moved."
        ),
    )
    parser.add_argument(
        "--invest-cash",
        action="store_true",
        help="Let the cash already held buy underweight assets on every run.",
    )


def build_refresh_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli refresh",
        description=(
            "Capture fresh snapshots for every asset of a portfolio file and "
            "write its rebalancing plan. Read-only: no broker is contacted "
            "and no order is submitted."
        ),
    )
    parser.add_argument("--portfolio", type=Path, required=True, help="Portfolio JSON file.")
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="Use the snapshots already in data_dir instead of downloading.",
    )
    _add_contribution_arguments(parser)
    return parser


def run_refresh(
    portfolio,
    provider_factory: Callable[[], HistoricalDataProvider] | None = None,
    now: Callable[[], datetime] | None = None,
    capture: bool = True,
    contribution: float = 0.0,
    invest_cash: bool | None = None,
    holdings_loader: Callable[[], Any] | None = None,
):
    """Capture the portfolio's snapshots and save its plan.

    Returns (report path, plan). Snapshots are downloaded with OHLC repair
    into ``portfolio.data_dir``; the verified plan is written to
    ``portfolio.report_dir/rebalance-<last close>.json``. A copy of the
    snapshots the plan used goes to ``report_dir/snapshots/<last close>/``
    (``archive_snapshots``), so the plan can later be recomputed exactly.
    """
    import argparse as _argparse

    from backtesting.rebalance import build_rebalance_plan, load_holdings_file
    from backtesting.reporting import save_rebalance_report

    clock = now or (lambda: datetime.now(timezone.utc))
    snapshots = {}
    for ticker in portfolio.tickers:
        path = portfolio.snapshot_path(ticker)
        if capture:
            path.parent.mkdir(parents=True, exist_ok=True)
            capture_snapshot(
                _argparse.Namespace(
                    ticker=ticker,
                    interval="1d",
                    period=portfolio.history,
                    start=None,
                    end=None,
                    out=path,
                    overwrite=True,
                    repair_ohlc=True,
                ),
                provider_factory=provider_factory,
                now=clock,
            )
        snapshot = load_snapshot(path)
        if snapshot.metadata.ticker.upper() != ticker:
            raise ValueError(f"{path} holds {snapshot.metadata.ticker}, not {ticker}.")
        snapshots[ticker] = snapshot

    holdings = (
        holdings_loader() if holdings_loader is not None
        else load_holdings_file(portfolio.holdings_file)
    )
    invest_cash = portfolio.invest_cash if invest_cash is None else invest_cash
    plan = build_rebalance_plan(
        {ticker: snapshot.bars for ticker, snapshot in snapshots.items()},
        holdings,
        portfolio.weights,
        portfolio.rule,
        portfolio.backtest_config,
        portfolio.tax_config,
        now=clock(),
        contribution=contribution,
        invest_cash=invest_cash,
    )
    report_path = portfolio.report_dir / f"rebalance-{plan.as_of.date().isoformat()}.json"
    save_rebalance_report(
        report_path,
        snapshots=snapshots,
        plan=plan,
        holdings=holdings,
        weights=portfolio.weights,
        backtest_config=portfolio.backtest_config,
        tax_config=portfolio.tax_config,
        generated_at=clock(),
        invest_cash=invest_cash,
    )
    from backtesting.reconcile import SNAPSHOT_ARCHIVE

    # Best effort: the plan is already written; a missing archive only makes
    # a later reconciliation of this day approximate.
    try:
        archive_snapshots(
            portfolio.report_dir / SNAPSHOT_ARCHIVE / plan.as_of.date().isoformat(),
            [portfolio.snapshot_path(ticker) for ticker in portfolio.tickers],
        )
    except OSError as exc:
        logging.getLogger(__name__).warning("Snapshot archive not written: %s", exc)
    return report_path, plan


def archive_snapshots(target_dir: Path, paths) -> Path:
    """Copy snapshot files into ``target_dir`` (written atomically).

    A rerun for the same price date replaces the copies, like it replaces
    the plan report of that date.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        path = Path(path)
        tmp = target_dir / f"{path.name}.tmp"
        tmp.write_bytes(path.read_bytes())
        tmp.replace(target_dir / path.name)
    return target_dir


def build_summary_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli summary",
        description=(
            "Summarize the verified rebalancing reports and dry-run journals "
            "of the last days as Markdown. Read-only: no broker is contacted "
            "and no order is submitted."
        ),
    )
    parser.add_argument(
        "--report-dir", type=Path, required=True, help="Directory with rebalance-*.json."
    )
    parser.add_argument("--days", type=int, default=7, help="Days to summarize (default 7).")
    parser.add_argument(
        "--out",
        type=Path,
        help=(
            "Also write the Markdown to this file. "
            f"{SUMMARY_DATE_PLACEHOLDER} in the path becomes the last day of the "
            "period (YYYY-MM-DD), e.g. reports/rebalance/weekly-summary-{date}.md."
        ),
    )
    parser.add_argument(
        "--reconcile",
        type=Path,
        metavar="PORTFOLIO",
        help=(
            "Also reconcile the same days for this portfolio file (see the "
            "reconcile command): the result is added to the summary, and with "
            "--out the details go to reconcile-{date}.md next to it. The exit "
            "code is 1 when the reconciliation fails."
        ),
    )
    return parser


def resolve_summary_out(out: Path, end: date) -> Path:
    """Replace ``{date}`` in ``out`` with ``end`` as YYYY-MM-DD."""
    return Path(str(out).replace(SUMMARY_DATE_PLACEHOLDER, end.isoformat()))


def run_summary_cli(args: argparse.Namespace, today: date | None = None) -> str:
    """Render the summary of ``args.report_dir``; write it to ``args.out``.

    A ``{date}`` placeholder in ``args.out`` is resolved to the last day of
    the period, and ``args.out`` is updated to the path actually written.
    """
    from backtesting.summary import render_markdown, summarize_reports

    summary = summarize_reports(args.report_dir, args.days, today)
    markdown = render_markdown(summary)
    args.reconcile_failed = False
    args.reconcile_out = None
    if getattr(args, "reconcile", None) is not None:
        section, args.reconcile_failed, args.reconcile_out = _summary_reconciliation(
            args, summary.end
        )
        markdown += section
    if args.out is not None:
        args.out = resolve_summary_out(args.out, summary.end)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    return markdown


def _summary_reconciliation(args: argparse.Namespace, end: date):
    """Reconcile the summary's days; return (Markdown section, failed, path).

    A reconciliation that cannot run is reported in the section and counts
    as failed; the summary itself is still written.
    """
    from backtesting.portfolio_file import load_portfolio_file
    from backtesting.reconcile import reconcile_reports
    from backtesting.reconcile import render_markdown as render_reconciliation

    lines = ["", "## Abgleich (reconcile)", ""]
    try:
        portfolio = load_portfolio_file(args.reconcile)
        result = reconcile_reports(portfolio, today=end, days=args.days)
    except (OSError, ValueError, TypeError) as exc:
        lines.append(f"Abgleich nicht möglich: {exc}")
        return "\n".join(lines) + "\n", True, None
    path = None
    if args.out is not None:
        path = resolve_summary_out(args.out.parent / "reconcile-{date}.md", end)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_reconciliation(result), encoding="utf-8")
    exact = sum(day.recomputation == "exact" for day in result.days)
    approximate = sum(day.recomputation == "approximate" for day in result.days)
    failed_days = [day.day.isoformat() for day in result.days if day.failed]
    lines.append(
        f"{len(result.days)} Plan/Pläne: {exact} exakt, {approximate} als Näherung "
        "nachgerechnet."
    )
    lines.append(
        "Ergebnis: "
        + (f"FEHLER an {', '.join(failed_days)}." if failed_days else "keine Fehler.")
    )
    if path is not None:
        lines.append(f"Details: `{path.name}`")
    return "\n".join(lines) + "\n", result.failed, path


def build_reconcile_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli reconcile",
        description=(
            "Recompute the rebalancing plans of the last days from their "
            "reports and compare them, and the risk limits, with the dry-run "
            "journals. Read-only: no network, no credentials, no order. "
            "Exits with 1 when an exact recomputation or the limits differ."
        ),
    )
    parser.add_argument(
        "--portfolio", type=Path, required=True,
        help="Portfolio file; its report_dir and data_dir are reconciled.",
    )
    parser.add_argument("--days", type=int, default=30, help="Days to reconcile (default 30).")
    parser.add_argument(
        "--out", type=Path,
        help=(
            "Also write the Markdown to this file; "
            f"{SUMMARY_DATE_PLACEHOLDER} becomes the last day (YYYY-MM-DD)."
        ),
    )
    return parser


def run_reconcile_cli(args: argparse.Namespace, today: date | None = None):
    """Reconcile ``args.portfolio``; return (Markdown, failed)."""
    from backtesting.portfolio_file import load_portfolio_file
    from backtesting.reconcile import reconcile_reports, render_markdown

    portfolio = load_portfolio_file(args.portfolio)
    result = reconcile_reports(portfolio, today=today or date.today(), days=args.days)
    markdown = render_markdown(result)
    if args.out is not None:
        args.out = resolve_summary_out(args.out, result.end)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    return markdown, result.failed


def format_rebalance(plan) -> str:
    tax_aware = (
        f", tax-aware, hard band {plan.rule.hard_band:.1%}"
        if plan.rule.hard_band is not None
        else ""
    )
    lines = [
        f"Rebalancing plan as of {plan.as_of.date()} "
        f"(band {plan.rule.band:.1%}, every {plan.rule.every_days} days"
        f"{', no sells' if not plan.rule.sells else ''}{tax_aware}).",
    ]
    if plan.stale:
        lines.append(
            f"WARNING: the data is older than {STALE_AFTER_DAYS} days; capture fresh snapshots."
        )
    lines.append(
        f"{'asset':10s} {'quantity':>12s} {'close':>10s} {'value':>12s} "
        f"{'weight %':>9s} {'target %':>9s} {'dev pts':>8s} {'unreal.':>11s}"
    )
    for row in plan.rows:
        lines.append(
            f"{row.asset:10s} {row.quantity:12.4f} {row.price:10.2f} {row.value:12,.2f} "
            f"{row.weight * 100:9.1f} {row.target_weight * 100:9.1f} "
            f"{row.deviation * 100:+8.1f} {row.unrealised_gain:11,.2f}"
        )
    deposit = f" + deposit {plan.contribution:,.2f}" if plan.contribution else ""
    lines.append(f"Cash {plan.cash:,.2f}{deposit} | equity {plan.equity:,.2f}")
    lines.append(plan.reason)
    if plan.orders:
        lines.append("Estimated orders (at the last close, NOT submitted):")
        for order in plan.orders:
            tax = f", est. tax {order.estimated_tax:,.2f}" if order.estimated_tax else ""
            if order.side == "SELL" and order.realised_gain:
                tax += f", taxable gain {order.realised_gain:,.2f}"
            lines.append(
                f"  {order.side:4s} {order.asset:10s} {order.quantity:12.4f} ~ "
                f"{order.notional:12,.2f} (fee {order.fee:,.2f}{tax})"
            )
        lines.append(
            f"Estimated tax {plan.estimated_tax:,.2f} | cash after {plan.cash_after:,.2f}"
        )
    if plan.allowance_left is not None:
        lines.append(
            f"Allowance used before {plan.allowance_used:,.2f} | left after the plan "
            f"{plan.allowance_left:,.2f}"
        )
    lines.append("Read-only report: nothing was sent to a broker.")
    return "\n".join(lines)


def build_bootstrap_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli bootstrap",
        description=(
            "Block bootstrap of a verified portfolio report: confidence "
            "intervals for annual return, Sharpe ratio and maximum drawdown "
            "of the strategy, its always-invested benchmark and their "
            "difference."
        ),
    )
    parser.add_argument(
        "--portfolio-report",
        type=Path,
        required=True,
        help="Verified report written by the portfolio command.",
    )
    parser.add_argument("--report", type=Path, help="Optional output path.")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument(
        "--block-bars",
        type=int,
        default=63,
        help="Length of the resampled blocks in bars (default: 63, a quarter).",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def run_bootstrap_cli(args: argparse.Namespace):
    """Return (report path or None, source report, BootstrapResult)."""
    from backtesting.bootstrap import BootstrapConfig, bootstrap_comparison
    from backtesting.reporting import load_portfolio_report, save_bootstrap_report

    source = load_portfolio_report(args.portfolio_report)
    if any(
        (source.get(run) or {}).get("contributed", 0.0)
        for run in ("strategy", "benchmark_always_invested")
    ):
        raise ValueError(
            "The portfolio report has savings plan contributions; its equity "
            "curves contain the deposits, so a bootstrap of their returns "
            "would count deposits as gains. Compare the money-weighted returns "
            "instead."
        )
    config = BootstrapConfig(
        samples=args.samples,
        block_bars=args.block_bars,
        confidence=args.confidence,
        seed=args.seed,
    )
    result = bootstrap_comparison(
        source["strategy"]["equity_curve"],
        source["benchmark_always_invested"]["equity_curve"],
        config,
    )
    path = None
    if args.report is not None:
        path = save_bootstrap_report(args.report, portfolio_report=source, result=result)
    return path, source, result


def format_bootstrap(source, result) -> str:
    labels = {
        "annual_return_pct": ("annual return %", "{:.1f}"),
        "sharpe_ratio": ("Sharpe ratio", "{:.2f}"),
        "max_drawdown_pct": ("max drawdown %", "{:.1f}"),
    }
    percent = round(result.config.confidence * 100)
    lines = [
        f"{len(source['snapshots'])} assets, {source['start'][:10]} to "
        f"{source['end'][:10]} ({result.returns} daily returns); "
        f"{result.config.samples} samples, blocks of {result.config.block_bars} "
        f"bars, seed {result.config.seed}, {percent} % intervals.",
        f"{'metric':16s} {'strategy':>22s} {'always invested':>22s} "
        f"{'difference':>22s} {'better':>7s}",
    ]
    for comparison in result.comparisons:
        name, pattern = labels[comparison.metric]

        def cell(value):
            return (
                f"{pattern.format(value.point)} "
                f"[{pattern.format(value.low)}, {pattern.format(value.high)}]"
            )

        marker = "*" if comparison.significant else " "
        lines.append(
            f"{name:16s} {cell(comparison.strategy):>22s} "
            f"{cell(comparison.benchmark):>22s} "
            f"{cell(comparison.difference):>21s}{marker} "
            f"{comparison.share_strategy_better * 100:6.0f}%"
        )
    lines.append(
        "*: the difference interval excludes zero. better: share of samples "
        "in which the strategy beat the benchmark (lower drawdown counts as "
        "better). Annual return uses 252 bars per year."
    )
    return "\n".join(lines)


def build_momentum_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli momentum",
        description=(
            "Research only (roadmap Stage 4): monthly momentum rotation "
            "across verified snapshots, compared with the static portfolio "
            "(yearly band rebalancing) and buy-and-hold on the same bars, "
            "costs and tax model. Not used by the bot."
        ),
    )
    parser.add_argument(
        "--snapshots",
        required=True,
        type=_path_list,
        help="Comma-separated .json/.csv snapshots, one per asset.",
    )
    parser.add_argument(
        "--lookback-months",
        type=_int_list,
        default=(6, 9, 12),
        help="Trailing return windows in months of 21 bars (default: 6,9,12).",
    )
    parser.add_argument(
        "--top-n",
        type=_int_list,
        default=(2, 3),
        help="Numbers of assets held (default: 2,3).",
    )
    parser.add_argument(
        "--absolute-filter",
        choices=ABSOLUTE_FILTERS,
        default="cash",
        help=(
            "Hold a selected asset only if its trailing return beats cash "
            "(default), zero, or always (none)."
        ),
    )
    parser.add_argument(
        "--warmup-bars",
        type=int,
        help="Bars before trading (default: the longest lookback).",
    )
    parser.add_argument(
        "--static-rebalance-bars",
        type=int,
        default=252,
        help="Rebalancing interval of the static portfolio (default: 252).",
    )
    parser.add_argument(
        "--static-band",
        type=float,
        default=0.03,
        help="Band of the static portfolio's rebalancing (default: 0.03).",
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--fee-rate", type=float, default=0.0)
    parser.add_argument("--slippage-rate", type=float, default=0.001)
    parser.add_argument(
        "--costs-from",
        type=Path,
        help="Take fee and slippage from a portfolio file (its \"costs\").",
    )
    parser.add_argument(
        "--cash-rate",
        type=float,
        default=0.0,
        help="Annual interest on uninvested cash (default: 0).",
    )
    _add_tax_arguments(parser)
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=0,
        help="Bootstrap every run against the static portfolio (0: off).",
    )
    parser.add_argument("--block-bars", type=int, default=63)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", type=Path, help="Optional verified JSON report.")
    return parser


def run_momentum_cli(args: argparse.Namespace):
    """Return (report path or None, study)."""
    from backtesting.bootstrap import BootstrapConfig
    from backtesting.momentum import BARS_PER_MONTH, MomentumConfig, run_momentum_study
    from backtesting.reporting import save_momentum_report

    snapshots = {}
    for path in args.snapshots:
        snapshot = load_snapshot(path)
        asset = snapshot.metadata.ticker.upper()
        if asset in snapshots:
            raise ValueError(f"Two snapshots are for {asset}.")
        snapshots[asset] = snapshot
    fee_rate, slippage_rate = args.fee_rate, args.slippage_rate
    if args.costs_from is not None:
        from backtesting.portfolio_file import load_portfolio_file

        costs = load_portfolio_file(args.costs_from).backtest_config
        fee_rate, slippage_rate = costs.fee_rate, costs.slippage_rate
    backtest_config = BacktestConfig(
        initial_capital=args.initial_capital,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        cash_rate=args.cash_rate,
    )
    tax_config = _tax_config(args)
    if tax_config is not None:
        unknown = (set(tax_config.exemptions) | tax_config.non_funds) - set(snapshots)
        if unknown:
            raise ValueError(
                f"--tax-exemptions or --tax-non-funds name unknown assets: {sorted(unknown)}."
            )
    configs = [
        MomentumConfig(months * BARS_PER_MONTH, top_n, args.absolute_filter)
        for months in args.lookback_months
        for top_n in args.top_n
    ]
    if len(configs) > MAX_MOMENTUM_CONFIGS:
        raise ValueError(
            f"At most {MAX_MOMENTUM_CONFIGS} configurations; keep the set small "
            "and fixed in advance."
        )
    bootstrap_config = None
    if args.bootstrap_samples:
        bootstrap_config = BootstrapConfig(
            samples=args.bootstrap_samples, block_bars=args.block_bars, seed=args.seed
        )
    study = run_momentum_study(
        {asset: snapshot.bars for asset, snapshot in snapshots.items()},
        configs,
        backtest_config,
        tax_config,
        warmup_bars=args.warmup_bars,
        static_rebalance_bars=args.static_rebalance_bars,
        static_band=args.static_band,
        bootstrap_config=bootstrap_config,
    )
    path = None
    if args.report is not None:
        path = save_momentum_report(
            args.report,
            snapshots=snapshots,
            study=study,
            backtest_config=backtest_config,
            tax_config=tax_config,
        )
    return path, study


def format_momentum(study: dict[str, Any]) -> str:
    lines = [
        f"{len(study['assets'])} assets, {study['start'][:10]} to "
        f"{study['end'][:10]} ({study['bars']} bars after {study['warmup_bars']} "
        "warm-up bars). Research only.",
        f"{'run':24s} {'pre-tax':>8s} {'taxed':>7s} {'sold':>7s} {'max DD':>7s} "
        f"{'sharpe':>7s} {'turn/y':>7s} {'fills':>6s} {'taxes':>10s} "
        f"{'tax sale':>10s} {'1st half':>9s} {'2nd half':>9s}",
    ]

    def number(value, pattern="{:7.2f}"):
        return pattern.format(value) if value is not None else f"{'-':>7s}"

    for row in study["rows"]:
        first, second = row["halves"]
        lines.append(
            f"{row['label']:24s} {row['pre_tax_annual_return_pct']:8.2f} "
            f"{row['annual_return_pct']:7.2f} "
            f"{number(row['after_sale_annual_return_pct'])} "
            f"{row['max_drawdown_pct']:7.1f} {row['sharpe_ratio']:7.2f} "
            f"{row['annual_turnover_pct']:6.0f}% {row['fills']:6d} "
            f"{row['taxes_paid']:10,.0f} {row['liquidation_tax']:10,.0f} "
            f"{first['annual_return_pct']:9.2f} {second['annual_return_pct']:9.2f}"
        )
    lines.append(
        "Returns in % p.a.: pre-tax, taxed (tax withheld, no final sale), "
        "sold (after the tax of a final sale). turn/y: one-way turnover per "
        "year. Halves: taxed equity, split at the middle bar "
        f"({study['rows'][0]['halves'][1]['start'][:10]})."
    )
    bootstrap = study.get("bootstrap")
    if bootstrap:
        lines.append(
            f"Bootstrap against static ({bootstrap['config']['samples']} samples, "
            f"blocks of {bootstrap['config']['block_bars']} bars, seed "
            f"{bootstrap['config']['seed']}): difference [interval], share better"
        )
        for label, metrics in bootstrap["results"].items():
            cells = []
            for metric, name, pattern in (
                ("annual_return_pct", "p.a.", "{:+.1f}"),
                ("sharpe_ratio", "sharpe", "{:+.2f}"),
                ("max_drawdown_pct", "DD", "{:+.1f}"),
            ):
                value = metrics[metric]
                difference = value["difference"]
                marker = "*" if value["significant"] else ""
                cells.append(
                    f"{name} {pattern.format(difference['point'])} "
                    f"[{pattern.format(difference['low'])}; "
                    f"{pattern.format(difference['high'])}]{marker} "
                    f"{value['share_better'] * 100:.0f}%"
                )
            lines.append(f"  {label:22s} " + " | ".join(cells))
        lines.append("*: interval excludes zero; lower drawdown counts as better.")
    return "\n".join(lines)


def build_convert_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli convert-currency",
        description=(
            "Convert a price snapshot into another currency with an FX "
            "snapshot, using the FX close of the same date or the latest "
            "earlier one."
        ),
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--fx-snapshot",
        type=Path,
        required=True,
        help="FX rate snapshot, e.g. EURUSD=X (USD per EUR).",
    )
    parser.add_argument("--currency", required=True, help="Target currency, e.g. EUR.")
    parser.add_argument(
        "--operation",
        choices=("divide", "multiply"),
        default="divide",
        help=(
            "divide: price / rate (USD prices with EURUSD give EUR); "
            "multiply: price * rate."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def convert_currency_cli(args: argparse.Namespace) -> Path:
    """Write ``args.snapshot`` converted with ``args.fx_snapshot``."""
    from backtesting.currency import convert_snapshot

    if args.out.suffix.lower() != ".json":
        raise ValueError("out must use a .json extension.")
    if args.out.exists() and not args.overwrite:
        raise ValueError(f"{args.out} already exists; pass --overwrite to replace it.")
    converted = convert_snapshot(
        load_snapshot(args.snapshot),
        load_snapshot(args.fx_snapshot),
        args.currency,
        args.operation,
    )
    return save_json_snapshot(converted, args.out)


def build_capture_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backtesting.cli capture",
        description=(
            "Download adjusted historical OHLCV data from Yahoo Finance and "
            "store it as a verified local snapshot."
        ),
    )
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--interval", default="1d")
    parser.add_argument(
        "--period",
        default="1y",
        help="Lookback period used when --start/--end are not given.",
    )
    parser.add_argument("--start", help="Start date (inclusive), e.g. 2024-01-01.")
    parser.add_argument("--end", help="End date (exclusive), e.g. 2025-01-01.")
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output .json snapshot or .csv snapshot (with metadata sidecar).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing snapshot file.",
    )
    parser.add_argument(
        "--repair-ohlc",
        action="store_true",
        help=(
            "Drop bars with missing or non-positive prices and move a High/Low "
            "up to 1%% inside the candle body onto it (larger errors drop the "
            "bar), and drop isolated one-bar spikes of more than 5%% that "
            "revert on the next bar. The snapshot's source records the repairs."
        ),
    )
    return parser


def capture_snapshot(
    args: argparse.Namespace,
    provider_factory: Callable[[], HistoricalDataProvider] | None = None,
    now: Callable[[], datetime] | None = None,
) -> Path:
    """Fetch historical bars and persist them as a verified snapshot."""
    suffix = args.out.suffix.lower()
    if suffix not in {".json", ".csv"}:
        raise ValueError("out must use a .json or .csv extension.")
    if args.out.exists() and not args.overwrite:
        raise ValueError(
            f"{args.out} already exists; pass --overwrite to replace it."
        )

    if provider_factory is None:
        # Imported lazily so running backtests never needs yfinance.
        from backtesting.data_provider import YahooFinanceDataProvider

        provider_factory = YahooFinanceDataProvider

    ticker = args.ticker.strip().upper()
    provider = provider_factory()
    fetch_options = {"repair": True} if getattr(args, "repair_ohlc", False) else {}
    bars = provider.fetch(
        ticker,
        period=args.period,
        interval=args.interval,
        start=args.start,
        end=args.end,
        **fetch_options,
    )
    captured_at = (now or (lambda: datetime.now(timezone.utc)))()
    source = CAPTURE_SOURCE
    repairs = getattr(provider, "last_repairs", None) if fetch_options else None
    if repairs and any(repairs.values()):
        # Record in the provenance that the data is not the raw download.
        source = (
            f"{CAPTURE_SOURCE} (repaired: {repairs['dropped']} bars dropped, "
            f"{repairs['clamped']} high/low clamped"
            + (f", {repairs['spikes']} spikes dropped" if repairs.get("spikes") else "")
            + ")"
        )

    snapshot = HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval=args.interval,
            source=source,
            captured_at=captured_at,
            prices_adjusted=True,
        ),
        bars=tuple(bars),
    )

    if suffix == ".json":
        return save_json_snapshot(snapshot, args.out)
    data_path, _ = save_csv_snapshot(snapshot, args.out)
    return data_path


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]

    if arguments and arguments[0] == CAPTURE_COMMAND:
        capture_parser = build_capture_parser()
        capture_args = capture_parser.parse_args(arguments[1:])
        try:
            snapshot_path = capture_snapshot(capture_args)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            capture_parser.error(str(exc))
        print(f"Snapshot captured: {snapshot_path}")
        return 0

    if arguments and arguments[0] == OPTIMIZE_COMMAND:
        optimize_parser = build_optimize_parser()
        optimize_args = optimize_parser.parse_args(arguments[1:])
        try:
            report_path = asyncio.run(run_optimization(optimize_args))
        except (OSError, TimeoutError, ValueError, TypeError, RuntimeError) as exc:
            optimize_parser.error(str(exc))
        print(f"Optimization completed. Verified report: {report_path}")
        return 0

    if arguments and arguments[0] == WALK_FORWARD_COMMAND:
        walk_forward_parser = build_walk_forward_parser()
        walk_forward_args = walk_forward_parser.parse_args(arguments[1:])
        try:
            report_path = asyncio.run(run_walk_forward_cli(walk_forward_args))
        except (OSError, TimeoutError, ValueError, TypeError, RuntimeError) as exc:
            walk_forward_parser.error(str(exc))
        print(f"Walk-forward completed. Verified report: {report_path}")
        return 0

    if arguments and arguments[0] == COMPARE_COMMAND:
        compare_parser = build_compare_parser()
        compare_args = compare_parser.parse_args(arguments[1:])
        try:
            report_path, results = asyncio.run(run_comparison(compare_args))
        except (OSError, TimeoutError, ValueError, TypeError, RuntimeError) as exc:
            compare_parser.error(str(exc))
        print(format_comparison(results))
        print(f"Comparison completed. Verified report: {report_path}")
        return 0

    if arguments and arguments[0] == PORTFOLIO_COMMAND:
        portfolio_parser = build_portfolio_parser()
        portfolio_args = portfolio_parser.parse_args(arguments[1:])
        try:
            report_path, result = asyncio.run(run_portfolio_cli(portfolio_args))
        except (OSError, TimeoutError, ValueError, TypeError, RuntimeError) as exc:
            portfolio_parser.error(str(exc))
        print(format_portfolio(result))
        print(f"Portfolio backtest completed. Verified report: {report_path}")
        return 0

    if arguments and arguments[0] == SIGNALS_COMMAND:
        signals_parser = build_signals_parser()
        signals_args = signals_parser.parse_args(arguments[1:])
        try:
            report_path, report = run_signals_cli(signals_args)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            signals_parser.error(str(exc))
        print(format_signals(report))
        if report_path is not None:
            print(f"Verified signal report: {report_path}")
        return 0

    if arguments and arguments[0] == REFRESH_COMMAND:
        from backtesting.portfolio_file import load_portfolio_file

        refresh_parser = build_refresh_parser()
        refresh_args = refresh_parser.parse_args(arguments[1:])
        try:
            portfolio = load_portfolio_file(refresh_args.portfolio)
            report_path, plan = run_refresh(
                portfolio,
                capture=not refresh_args.no_capture,
                contribution=refresh_args.contribution,
                invest_cash=True if refresh_args.invest_cash else None,
            )
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            refresh_parser.error(str(exc))
        print(f"Portfolio: {portfolio.name}")
        print(format_rebalance(plan))
        print(f"Verified rebalancing report: {report_path}")
        return 0

    if arguments and arguments[0] == SUMMARY_COMMAND:
        summary_parser = build_summary_parser()
        summary_args = summary_parser.parse_args(arguments[1:])
        try:
            markdown = run_summary_cli(summary_args)
        except (OSError, ValueError, TypeError) as exc:
            summary_parser.error(str(exc))
        print(markdown, end="")
        if summary_args.out is not None:
            print(f"Summary written: {summary_args.out}")
        if summary_args.reconcile_out is not None:
            print(f"Reconciliation written: {summary_args.reconcile_out}")
        return 1 if summary_args.reconcile_failed else 0

    if arguments and arguments[0] == RECONCILE_COMMAND:
        reconcile_parser = build_reconcile_parser()
        reconcile_args = reconcile_parser.parse_args(arguments[1:])
        try:
            markdown, failed = run_reconcile_cli(reconcile_args)
        except (OSError, ValueError, TypeError) as exc:
            reconcile_parser.error(str(exc))
        print(markdown, end="")
        if reconcile_args.out is not None:
            print(f"Reconciliation written: {reconcile_args.out}")
        return 1 if failed else 0

    if arguments and arguments[0] == REBALANCE_COMMAND:
        rebalance_parser = build_rebalance_parser()
        rebalance_args = rebalance_parser.parse_args(arguments[1:])
        try:
            report_path, plan = run_rebalance_cli(rebalance_args)
        except (OSError, ValueError, TypeError) as exc:
            rebalance_parser.error(str(exc))
        print(format_rebalance(plan))
        if report_path is not None:
            print(f"Verified rebalancing report: {report_path}")
        return 0

    if arguments and arguments[0] == BOOTSTRAP_COMMAND:
        bootstrap_parser = build_bootstrap_parser()
        bootstrap_args = bootstrap_parser.parse_args(arguments[1:])
        try:
            report_path, source, result = run_bootstrap_cli(bootstrap_args)
        except (OSError, ValueError, TypeError) as exc:
            bootstrap_parser.error(str(exc))
        print(format_bootstrap(source, result))
        if report_path is not None:
            print(f"Verified bootstrap report: {report_path}")
        return 0

    if arguments and arguments[0] == MOMENTUM_COMMAND:
        momentum_parser = build_momentum_parser()
        momentum_args = momentum_parser.parse_args(arguments[1:])
        try:
            report_path, study = run_momentum_cli(momentum_args)
        except (OSError, ValueError, TypeError) as exc:
            momentum_parser.error(str(exc))
        print(format_momentum(study))
        if report_path is not None:
            print(f"Verified momentum report: {report_path}")
        return 0

    if arguments and arguments[0] == CONVERT_COMMAND:
        convert_parser = build_convert_parser()
        convert_args = convert_parser.parse_args(arguments[1:])
        try:
            converted_path = convert_currency_cli(convert_args)
        except (OSError, ValueError, TypeError) as exc:
            convert_parser.error(str(exc))
        print(f"Converted snapshot: {converted_path}")
        return 0

    if arguments and arguments[0] == STRATEGIES_COMMAND:
        print(format_strategies())
        return 0

    parser = build_parser()
    args = parser.parse_args(arguments)

    try:
        report_path = asyncio.run(run_backtest(args))
    except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Backtest completed. Verified report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
