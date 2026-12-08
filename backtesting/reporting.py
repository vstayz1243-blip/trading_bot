from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backtesting.models import BacktestConfig, BacktestResult, StrategyConfig
from backtesting.optimization import (
    BacktestSummary,
    OptimizationConfig,
    OptimizationResult,
    ParameterGrid,
)
from backtesting.snapshots import HistoricalDataSnapshot, snapshot_checksum
from backtesting.walk_forward import WalkForwardConfig, WalkForwardResult


REPORT_SCHEMA_VERSION = 1
OPTIMIZATION_REPORT_TYPE = "strategy_optimization"
WALK_FORWARD_REPORT_TYPE = "walk_forward_optimization"


class BacktestReportError(ValueError):
    """Raised when a persisted backtest report is invalid or altered."""


def save_backtest_report(
    path: str | Path,
    *,
    snapshot: HistoricalDataSnapshot,
    result: BacktestResult,
    strategy_config: StrategyConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a reproducible backtest result and its exact input identity."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, BacktestResult):
        raise TypeError("result must be a BacktestResult.")
    if not isinstance(strategy_config, StrategyConfig):
        raise TypeError("strategy_config must be a StrategyConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": generated_at.isoformat(),
        "snapshot": _snapshot_to_dict(snapshot),
        "strategy_config": _strategy_config_to_dict(strategy_config),
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "result": _result_to_dict(result),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def load_backtest_report(path: str | Path) -> dict[str, Any]:
    """Load a report only if its complete persisted content verifies."""
    return _load_verified_report(path, "Backtest report")


def save_optimization_report(
    path: str | Path,
    *,
    snapshot: HistoricalDataSnapshot,
    result: OptimizationResult,
    parameter_grid: ParameterGrid,
    optimization_config: OptimizationConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a grid search, its ranking and its out-of-sample result."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, OptimizationResult):
        raise TypeError("result must be an OptimizationResult.")
    if not isinstance(parameter_grid, ParameterGrid):
        raise TypeError("parameter_grid must be a ParameterGrid.")
    if not isinstance(optimization_config, OptimizationConfig):
        raise TypeError("optimization_config must be an OptimizationConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": OPTIMIZATION_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "snapshot": _snapshot_to_dict(snapshot),
        "parameter_grid": _parameter_grid_to_dict(parameter_grid),
        "optimization_config": {
            "objective": optimization_config.objective.value,
            "train_fraction": optimization_config.train_fraction,
            "min_train_trades": optimization_config.min_train_trades,
            "max_candidates": optimization_config.max_candidates,
        },
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "split": {
            "train_bars": result.train_bars,
            "test_bars": result.test_bars,
            "train_end": result.train_end.isoformat(),
            "test_start": result.test_start.isoformat(),
        },
        "candidates": [
            {
                "rank": rank,
                "strategy_config": _strategy_config_to_dict(
                    candidate.strategy_config
                ),
                "score": candidate.score,
                "eligible": candidate.eligible,
                "train_summary": _summary_to_dict(candidate.train_summary),
            }
            for rank, candidate in enumerate(result.candidates, start=1)
        ],
        "best_config": (
            None
            if result.best_config is None
            else _strategy_config_to_dict(result.best_config)
        ),
        "out_of_sample_result": (
            None
            if result.out_of_sample_result is None
            else _result_to_dict(result.out_of_sample_result)
        ),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def save_walk_forward_report(
    path: str | Path,
    *,
    snapshot: HistoricalDataSnapshot,
    result: WalkForwardResult,
    parameter_grid: ParameterGrid,
    walk_forward_config: WalkForwardConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a walk-forward run, its windows and the buy-and-hold benchmark."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, WalkForwardResult):
        raise TypeError("result must be a WalkForwardResult.")
    if not isinstance(parameter_grid, ParameterGrid):
        raise TypeError("parameter_grid must be a ParameterGrid.")
    if not isinstance(walk_forward_config, WalkForwardConfig):
        raise TypeError("walk_forward_config must be a WalkForwardConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    stability = result.stability
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": WALK_FORWARD_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "snapshot": _snapshot_to_dict(snapshot),
        "parameter_grid": _parameter_grid_to_dict(parameter_grid),
        "walk_forward_config": {
            "train_bars": walk_forward_config.train_bars,
            "test_bars": walk_forward_config.test_bars,
            "anchored": walk_forward_config.anchored,
            "objective": walk_forward_config.objective.value,
            "min_train_trades": walk_forward_config.min_train_trades,
            "max_candidates": walk_forward_config.max_candidates,
            "max_windows": walk_forward_config.max_windows,
        },
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "windows": [
            {
                "index": window.index,
                "train_start": window.train_start.isoformat(),
                "train_end": window.train_end.isoformat(),
                "test_start": window.test_start.isoformat(),
                "test_end": window.test_end.isoformat(),
                "train_bars": window.train_bars,
                "test_bars": window.test_bars,
                "starting_capital": window.starting_capital,
                "ending_capital": window.ending_capital,
                "best_config": (
                    None
                    if window.best_config is None
                    else _strategy_config_to_dict(window.best_config)
                ),
                "train_summary": (
                    None
                    if window.best_candidate is None
                    else _summary_to_dict(window.best_candidate.train_summary)
                ),
                "test_summary": (
                    None
                    if window.test_result is None
                    else _summary_to_dict(
                        BacktestSummary.from_result(window.test_result)
                    )
                ),
            }
            for window in result.windows
        ],
        "out_of_sample": _summary_to_dict(result.summary),
        "benchmark_buy_and_hold": _summary_to_dict(result.benchmark),
        "excess_return_pct": result.excess_return_pct,
        "parameter_stability": {
            "windows": stability.windows,
            "windows_with_selection": stability.windows_with_selection,
            "distinct_configs": stability.distinct_configs,
            "most_common_config": (
                None
                if stability.most_common_config is None
                else _strategy_config_to_dict(stability.most_common_config)
            ),
            "most_common_count": stability.most_common_count,
        },
        "equity_curve": list(result.equity_curve),
        "benchmark_equity_curve": list(result.benchmark_equity_curve),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def load_walk_forward_report(path: str | Path) -> dict[str, Any]:
    """Load a walk-forward report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Walk-forward report")
    if payload.get("report_type") != WALK_FORWARD_REPORT_TYPE:
        raise BacktestReportError(
            "Walk-forward report has an unexpected report type."
        )
    return payload


def load_optimization_report(path: str | Path) -> dict[str, Any]:
    """Load an optimization report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Optimization report")
    if payload.get("report_type") != OPTIMIZATION_REPORT_TYPE:
        raise BacktestReportError(
            "Optimization report has an unexpected report type."
        )
    return payload


def _load_verified_report(path: str | Path, label: str) -> dict[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            document = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise BacktestReportError(f"{label} cannot be read.") from exc

    if not isinstance(document, dict):
        raise BacktestReportError(f"{label} must be a JSON object.")

    checksum = document.get("checksum_sha256")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise BacktestReportError(f"{label} checksum is missing or invalid.")

    payload = {
        key: value
        for key, value in document.items()
        if key != "checksum_sha256"
    }
    if _checksum(payload) != checksum:
        raise BacktestReportError(f"{label} checksum does not match data.")
    if payload.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise BacktestReportError(f"Unsupported {label.lower()} schema version.")

    return payload


def _snapshot_to_dict(snapshot: HistoricalDataSnapshot) -> dict[str, Any]:
    return {
        "ticker": snapshot.metadata.ticker,
        "interval": snapshot.metadata.interval,
        "source": snapshot.metadata.source,
        "captured_at": snapshot.metadata.captured_at.isoformat(),
        "prices_adjusted": snapshot.metadata.prices_adjusted,
        "checksum_sha256": snapshot_checksum(snapshot),
    }


def _parameter_grid_to_dict(parameter_grid: ParameterGrid) -> dict[str, Any]:
    return {
        "sma_fast_periods": list(parameter_grid.sma_fast_periods),
        "sma_slow_periods": list(parameter_grid.sma_slow_periods),
        "rsi_periods": list(parameter_grid.rsi_periods),
        "rsi_entry_levels": list(parameter_grid.rsi_entry_levels),
        "rsi_exit_levels": list(parameter_grid.rsi_exit_levels),
    }


def _summary_to_dict(summary: BacktestSummary) -> dict[str, Any]:
    return {
        "total_return_pct": summary.total_return_pct,
        "max_drawdown_pct": summary.max_drawdown_pct,
        "sharpe_ratio": summary.sharpe_ratio,
        "win_rate_pct": summary.win_rate_pct,
        "total_trades": summary.total_trades,
    }


def _strategy_config_to_dict(strategy_config: StrategyConfig) -> dict[str, Any]:
    return {
        "sma_fast_period": strategy_config.sma_fast_period,
        "sma_slow_period": strategy_config.sma_slow_period,
        "rsi_period": strategy_config.rsi_period,
        "rsi_entry_level": strategy_config.rsi_entry_level,
        "rsi_exit_level": strategy_config.rsi_exit_level,
    }


def _backtest_config_to_dict(backtest_config: BacktestConfig) -> dict[str, Any]:
    return {
        "initial_capital": backtest_config.initial_capital,
        "fee_rate": backtest_config.fee_rate,
        "slippage_rate": backtest_config.slippage_rate,
        "max_order_value": backtest_config.max_order_value,
        "max_position_value": backtest_config.max_position_value,
        "stop_loss_pct": backtest_config.stop_loss_pct,
    }


def _result_to_dict(result: BacktestResult) -> dict[str, Any]:
    return {
        "initial_capital": result.initial_capital,
        "final_capital": result.final_capital,
        "total_return_pct": result.total_return_pct,
        "max_drawdown_pct": result.max_drawdown_pct,
        "sharpe_ratio": result.sharpe_ratio,
        "win_rate_pct": result.win_rate_pct,
        "total_trades": result.total_trades,
        "trades": [
            {
                "entry_time": trade.entry_time.isoformat(),
                "exit_time": trade.exit_time.isoformat(),
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "quantity": trade.quantity,
                "entry_fee": trade.entry_fee,
                "exit_fee": trade.exit_fee,
                "pnl": trade.pnl,
                "return_pct": trade.return_pct,
                "exit_reason": trade.exit_reason,
            }
            for trade in result.trades
        ],
        "equity_curve": list(result.equity_curve),
        "open_position": (
            None
            if result.open_position is None
            else {
                "entry_time": result.open_position.entry_time.isoformat(),
                "entry_price": result.open_position.entry_price,
                "quantity": result.open_position.quantity,
                "entry_fee": result.open_position.entry_fee,
                "market_price": result.open_position.market_price,
                "liquidation_value": result.open_position.liquidation_value,
                "unrealized_pnl": result.open_position.unrealized_pnl,
            }
        ),
    }


def _checksum(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _write_text(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, destination)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise

    return destination
