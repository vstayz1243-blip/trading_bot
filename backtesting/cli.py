from __future__ import annotations

import argparse
import asyncio
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol, Sequence

from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig
from backtesting.reporting import save_backtest_report
from backtesting.service import BacktestService
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    load_csv_snapshot,
    load_json_snapshot,
    save_csv_snapshot,
    save_json_snapshot,
)
from computing.orchestrator import ComputingOrchestrator


# Extra time to wait for the result after the CPU task timeout, so the
# task's own TaskTimeoutError is reported instead of a generic wait timeout.
RESULT_WAIT_GRACE_SECONDS = 5.0
CAPTURE_COMMAND = "capture"
CAPTURE_SOURCE = "yahoo_finance"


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
    parser.add_argument("--sma-fast-period", type=int, default=20)
    parser.add_argument("--sma-slow-period", type=int, default=50)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--rsi-entry-level", type=float, default=30.0)
    parser.add_argument("--rsi-exit-level", type=float, default=70.0)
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
            metadata={
                "requested_by": "backtesting-cli",
                "timeout_seconds": args.timeout,
            },
        )
        result = await service.wait_for_result(
            task.task_id,
            timeout=args.timeout + RESULT_WAIT_GRACE_SECONDS,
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
    bars = provider_factory().fetch(
        ticker,
        period=args.period,
        interval=args.interval,
        start=args.start,
        end=args.end,
    )
    captured_at = (now or (lambda: datetime.now(timezone.utc)))()

    snapshot = HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval=args.interval,
            source=CAPTURE_SOURCE,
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
