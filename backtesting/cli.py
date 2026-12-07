from __future__ import annotations

import argparse
import asyncio
import math
from pathlib import Path
from typing import Callable, Sequence

from backtesting.models import BacktestConfig, StrategyConfig
from backtesting.reporting import save_backtest_report
from backtesting.service import BacktestService
from backtesting.snapshots import load_csv_snapshot, load_json_snapshot
from computing.orchestrator import ComputingOrchestrator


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
    parser.add_argument("--sma-fast-period", type=int, default=20)
    parser.add_argument("--sma-slow-period", type=int, default=50)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--rsi-entry-level", type=float, default=30.0)
    parser.add_argument("--rsi-exit-level", type=float, default=70.0)
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Maximum seconds to wait for the backtest result; does not terminate a running CPU process.",
    )
    return parser


def load_snapshot(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json_snapshot(path)
    if suffix == ".csv":
        return load_csv_snapshot(path)
    raise ValueError("snapshot must use a .json or .csv extension.")


async def run_backtest(
    args: argparse.Namespace,
    orchestrator_factory: Callable[[], ComputingOrchestrator] = ComputingOrchestrator,
) -> Path:
    """Run a verified local snapshot through the CPU backtesting pipeline."""
    snapshot = load_snapshot(args.snapshot)
    strategy_config = StrategyConfig(
        sma_fast_period=args.sma_fast_period,
        sma_slow_period=args.sma_slow_period,
        rsi_period=args.rsi_period,
        rsi_entry_level=args.rsi_entry_level,
        rsi_exit_level=args.rsi_exit_level,
    )
    backtest_config = BacktestConfig(
        initial_capital=args.initial_capital,
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
    )
    if (
        isinstance(args.timeout, bool)
        or not isinstance(args.timeout, (int, float))
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        raise ValueError("timeout must be positive and finite.")

    orchestrator = orchestrator_factory()
    service = BacktestService(orchestrator)

    try:
        task = await service.submit_snapshot(
            snapshot,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
            metadata={"requested_by": "backtesting-cli"},
        )
        result = await service.wait_for_result(
            task.task_id,
            timeout=args.timeout,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report_path = asyncio.run(run_backtest(args))
    except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Backtest completed. Verified report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
