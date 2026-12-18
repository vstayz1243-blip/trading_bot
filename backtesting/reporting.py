from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from backtesting.models import (
    AnyStrategyConfig,
    BacktestConfig,
    BacktestResult,
)
from backtesting.bootstrap import BootstrapResult, Interval
from backtesting.grids import AnyParameterGrid
from backtesting.optimization import (
    BacktestSummary,
    OptimizationConfig,
    OptimizationResult,
)
from backtesting.portfolio import PortfolioConfig, PortfolioResult, PortfolioRun
from backtesting.rebalance import Holdings, RebalancePlan
from backtesting.signals import SignalReport
from backtesting.snapshots import HistoricalDataSnapshot, snapshot_checksum
from backtesting.strategies import (
    parameter_grid_to_dict,
    spec_for_config,
    spec_for_grid,
    strategy_config_from_dict,
    strategy_config_to_dict,
)
from backtesting.taxes import TaxConfig
from backtesting.walk_forward import (
    ParameterStability,
    WalkForwardConfig,
    WalkForwardResult,
)


REPORT_SCHEMA_VERSION = 1
OPTIMIZATION_REPORT_TYPE = "strategy_optimization"
WALK_FORWARD_REPORT_TYPE = "walk_forward_optimization"
COMPARISON_REPORT_TYPE = "strategy_comparison"
PORTFOLIO_REPORT_TYPE = "portfolio_backtest"
SIGNAL_REPORT_TYPE = "portfolio_signals"
BOOTSTRAP_REPORT_TYPE = "portfolio_bootstrap"
REBALANCE_REPORT_TYPE = "rebalance_plan"
MOMENTUM_REPORT_TYPE = "momentum_study"


class BacktestReportError(ValueError):
    """Raised when a persisted backtest report is invalid or altered."""


def save_backtest_report(
    path: str | Path,
    *,
    snapshot: HistoricalDataSnapshot,
    result: BacktestResult,
    strategy_config: AnyStrategyConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a reproducible backtest result and its exact input identity."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, BacktestResult):
        raise TypeError("result must be a BacktestResult.")
    spec_for_config(strategy_config)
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
    parameter_grid: AnyParameterGrid,
    optimization_config: OptimizationConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a grid search, its ranking and its out-of-sample result."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, OptimizationResult):
        raise TypeError("result must be an OptimizationResult.")
    spec_for_grid(parameter_grid)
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
    parameter_grid: AnyParameterGrid,
    walk_forward_config: WalkForwardConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a walk-forward run, its windows and the buy-and-hold benchmark."""
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not isinstance(result, WalkForwardResult):
        raise TypeError("result must be a WalkForwardResult.")
    spec_for_grid(parameter_grid)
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
        "walk_forward_config": _walk_forward_config_to_dict(walk_forward_config),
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
        "parameter_stability": _stability_to_dict(stability),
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


def save_strategy_comparison_report(
    path: str | Path,
    *,
    snapshot: HistoricalDataSnapshot,
    results: Mapping[str, WalkForwardResult],
    parameter_grids: Mapping[str, AnyParameterGrid],
    walk_forward_config: WalkForwardConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
) -> Path:
    """Persist walk-forward results of several strategies on one snapshot.

    Strategies are ranked by their out-of-sample value of the walk-forward
    objective, highest first.
    """
    if not isinstance(snapshot, HistoricalDataSnapshot):
        raise TypeError("snapshot must be a HistoricalDataSnapshot.")
    if not results or set(results) != set(parameter_grids):
        raise ValueError("results and parameter_grids must name the same strategies.")
    for name, result in results.items():
        if not isinstance(result, WalkForwardResult):
            raise TypeError(f"result for {name} must be a WalkForwardResult.")
        if spec_for_grid(parameter_grids[name]).name != name:
            raise ValueError(f"parameter grid for {name} belongs to another strategy.")
    if not isinstance(walk_forward_config, WalkForwardConfig):
        raise TypeError("walk_forward_config must be a WalkForwardConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    objective = walk_forward_config.objective
    ranking = sorted(
        results,
        key=lambda name: -results[name].summary.score(objective),
    )
    first = next(iter(results.values()))

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": COMPARISON_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "snapshot": _snapshot_to_dict(snapshot),
        "walk_forward_config": _walk_forward_config_to_dict(walk_forward_config),
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "test_start": first.windows[0].test_start.isoformat(),
        "test_end": first.windows[-1].test_end.isoformat(),
        "benchmark_buy_and_hold": _summary_to_dict(first.benchmark),
        "ranking": ranking,
        "strategies": {
            name: {
                "parameter_grid": _parameter_grid_to_dict(parameter_grids[name]),
                "out_of_sample": _summary_to_dict(result.summary),
                "excess_return_pct": result.excess_return_pct,
                "parameter_stability": _stability_to_dict(result.stability),
                "latest_config": _latest_config(result),
                "equity_curve": list(result.equity_curve),
            }
            for name, result in results.items()
        },
        "benchmark_equity_curve": list(first.benchmark_equity_curve),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def load_strategy_comparison_report(path: str | Path) -> dict[str, Any]:
    """Load a comparison report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Comparison report")
    if payload.get("report_type") != COMPARISON_REPORT_TYPE:
        raise BacktestReportError(
            "Comparison report has an unexpected report type."
        )
    return payload


def save_portfolio_report(
    path: str | Path,
    *,
    snapshots: Mapping[str, HistoricalDataSnapshot],
    result: PortfolioResult,
    strategy_config: AnyStrategyConfig,
    portfolio_config: PortfolioConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
    signal_snapshots: Mapping[str, HistoricalDataSnapshot] | None = None,
    tax_config: TaxConfig | None = None,
    always_invested: bool = False,
) -> Path:
    """Persist a portfolio backtest with its always-invested benchmark.

    With ``always_invested`` the strategy was the always-invested portfolio
    with a stop; ``strategy_config`` is then recorded but was not used.
    """
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")
    if not isinstance(result, PortfolioResult):
        raise TypeError("result must be a PortfolioResult.")
    if set(snapshots) != set(result.assets):
        raise ValueError("snapshots must name exactly the portfolio's assets.")
    for snapshot in snapshots.values():
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshots must map to HistoricalDataSnapshot.")
    spec_for_config(strategy_config)
    if not isinstance(portfolio_config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": PORTFOLIO_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "snapshots": {
            asset: _snapshot_to_dict(snapshots[asset]) for asset in result.assets
        },
        "signal_snapshots": _signal_snapshots_to_dict(
            signal_snapshots, result.proxied_assets
        ),
        "strategy_config": _strategy_config_to_dict(strategy_config),
        "portfolio_config": {
            "weights": dict(result.weights),
            "rebalance_bars": portfolio_config.rebalance_bars,
            "rebalance_tolerance": portfolio_config.rebalance_tolerance,
            "warmup_bars": result.warmup_bars,
            "trailing_stop": portfolio_config.trailing_stop,
            "stop_cooldown_bars": portfolio_config.stop_cooldown_bars,
            "contribution": portfolio_config.contribution,
            "contribution_bars": portfolio_config.contribution_bars,
            "rebalance_sells": portfolio_config.rebalance_sells,
        },
        "always_invested_strategy": always_invested,
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "tax_config": (
            None
            if tax_config is None
            else {
                "rate": tax_config.rate,
                "allowance": tax_config.allowance,
                "default_exemption": tax_config.default_exemption,
                "exemptions": dict(tax_config.exemptions),
                "vorabpauschale": tax_config.vorabpauschale,
                "base_rates": {
                    str(year): rate for year, rate in sorted(tax_config.base_rates.items())
                },
                "non_funds": sorted(tax_config.non_funds),
            }
        ),
        "start": result.start.isoformat(),
        "end": result.end.isoformat(),
        "bars": result.bars,
        "excess_return_pct": result.excess_return_pct,
        "strategy": _portfolio_run_to_dict(result.strategy),
        "benchmark_always_invested": _portfolio_run_to_dict(result.benchmark),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def load_portfolio_report(path: str | Path) -> dict[str, Any]:
    """Load a portfolio report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Portfolio report")
    if payload.get("report_type") != PORTFOLIO_REPORT_TYPE:
        raise BacktestReportError(
            "Portfolio report has an unexpected report type."
        )
    return payload


def save_bootstrap_report(
    path: str | Path,
    *,
    portfolio_report: Mapping[str, Any],
    result: BootstrapResult,
    generated_at: datetime | None = None,
) -> Path:
    """Persist bootstrap intervals for a verified portfolio report.

    The source report is referenced by its checksum; its assets, period
    and configurations are copied so the result can be read on its own.
    """
    if not isinstance(result, BootstrapResult):
        raise TypeError("result must be a BootstrapResult.")
    if portfolio_report.get("report_type") != PORTFOLIO_REPORT_TYPE:
        raise ValueError("portfolio_report must be a loaded portfolio report.")
    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    def interval(value: Interval) -> dict[str, float]:
        return {"point": value.point, "low": value.low, "high": value.high}

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": BOOTSTRAP_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "portfolio_report_checksum_sha256": _checksum(dict(portfolio_report)),
        "assets": sorted(portfolio_report["snapshots"]),
        "start": portfolio_report["start"],
        "end": portfolio_report["end"],
        "strategy_config": portfolio_report["strategy_config"],
        "portfolio_config": portfolio_report["portfolio_config"],
        "backtest_config": portfolio_report["backtest_config"],
        "bootstrap_config": {
            "samples": result.config.samples,
            "block_bars": result.config.block_bars,
            "confidence": result.config.confidence,
            "seed": result.config.seed,
            "periods_per_year": result.config.periods_per_year,
        },
        "returns": result.returns,
        "metrics": {
            comparison.metric: {
                "strategy": interval(comparison.strategy),
                "benchmark_always_invested": interval(comparison.benchmark),
                "difference": interval(comparison.difference),
                "share_strategy_better": comparison.share_strategy_better,
                "significant": comparison.significant,
            }
            for comparison in result.comparisons
        },
    }
    document = {**payload, "checksum_sha256": _checksum(payload)}
    return _write_text(path, _canonical_json(document) + "\n")


def save_rebalance_report(
    path: str | Path,
    *,
    snapshots: Mapping[str, HistoricalDataSnapshot],
    plan: RebalancePlan,
    holdings: Holdings,
    weights: Mapping[str, float],
    backtest_config: BacktestConfig,
    tax_config: TaxConfig | None = None,
    generated_at: datetime | None = None,
    invest_cash: bool | None = None,
) -> Path:
    """Persist a read-only rebalancing plan; no order is submitted.

    ``invest_cash`` (if given) is recorded so the plan can be recomputed.
    """
    if not isinstance(plan, RebalancePlan):
        raise TypeError("plan must be a RebalancePlan.")
    assets = [row.asset for row in plan.rows]
    if set(snapshots) != set(assets):
        raise ValueError("snapshots must name exactly the plan's assets.")
    generated_at = generated_at or datetime.now(timezone.utc)
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": REBALANCE_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "orders_submitted": False,
        "as_of": plan.as_of.isoformat(),
        "stale": plan.stale,
        "snapshots": {asset: _snapshot_to_dict(snapshots[asset]) for asset in assets},
        "weights": dict(weights),
        "rule": {
            "band": plan.rule.band,
            "every_days": plan.rule.every_days,
            "sells": plan.rule.sells,
            "hard_band": plan.rule.hard_band,
            "min_order": plan.rule.min_order,
            "buys": plan.rule.buys,
        },
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "tax_config": None
        if tax_config is None
        else {
            "rate": tax_config.rate,
            "allowance": tax_config.allowance,
            "default_exemption": tax_config.default_exemption,
            "exemptions": dict(tax_config.exemptions),
        },
        "holdings": {
            "cash": holdings.cash,
            "last_rebalance": (
                holdings.last_rebalance.isoformat() if holdings.last_rebalance else None
            ),
            "allowance_used": holdings.allowance_used,
            "loss_pot": holdings.loss_pot,
            "taxed_income": holdings.taxed_income,
            "tax_year": holdings.tax_year,
            "lots": {
                asset: [
                    {
                        "quantity": lot.quantity,
                        "unit_cost": lot.unit_cost,
                        "bought": lot.bought.isoformat() if lot.bought else None,
                    }
                    for lot in lots
                ]
                for asset, lots in holdings.lots.items()
            },
        },
        "equity": plan.equity,
        "due": plan.due,
        "reason": plan.reason,
        "rows": [
            {
                "asset": row.asset,
                "quantity": row.quantity,
                "price": row.price,
                "value": row.value,
                "weight": row.weight,
                "target_weight": row.target_weight,
                "deviation": row.deviation,
                "unrealised_gain": row.unrealised_gain,
            }
            for row in plan.rows
        ],
        "orders": [
            {
                "side": order.side,
                "asset": order.asset,
                "quantity": order.quantity,
                "price": order.price,
                "notional": order.notional,
                "fee": order.fee,
                "estimated_tax": order.estimated_tax,
                "realised_gain": order.realised_gain,
            }
            for order in plan.orders
        ],
        "estimated_tax": plan.estimated_tax,
        "allowance_used": plan.allowance_used,
        "allowance_left": plan.allowance_left,
        "contribution": plan.contribution,
        "cash_after": plan.cash_after,
    }
    if invest_cash is not None:
        payload["invest_cash"] = bool(invest_cash)
    document = {**payload, "checksum_sha256": _checksum(payload)}
    return _write_text(path, _canonical_json(document) + "\n")


def load_rebalance_report(path: str | Path) -> dict[str, Any]:
    """Load a rebalancing plan only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Rebalance report")
    if payload.get("report_type") != REBALANCE_REPORT_TYPE:
        raise BacktestReportError("Rebalance report has an unexpected report type.")
    return payload


def save_momentum_report(
    path: str | Path,
    *,
    snapshots: Mapping[str, HistoricalDataSnapshot],
    study: Mapping[str, Any],
    backtest_config: BacktestConfig,
    tax_config: TaxConfig | None = None,
    generated_at: datetime | None = None,
) -> Path:
    """Persist a momentum study (``backtesting.momentum.run_momentum_study``).

    Research only (roadmap Stage 4): the figures of every run, no curves.
    """
    if set(snapshots) != set(study.get("assets", ())):
        raise ValueError("snapshots must name exactly the study's assets.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")
    if tax_config is not None and not isinstance(tax_config, TaxConfig):
        raise TypeError("tax_config must be a TaxConfig.")
    generated_at = generated_at or datetime.now(timezone.utc)
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": MOMENTUM_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "snapshots": {
            asset: _snapshot_to_dict(snapshots[asset]) for asset in study["assets"]
        },
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "tax_config": (
            None
            if tax_config is None
            else {
                "rate": tax_config.rate,
                "allowance": tax_config.allowance,
                "default_exemption": tax_config.default_exemption,
                "exemptions": dict(tax_config.exemptions),
                "vorabpauschale": tax_config.vorabpauschale,
                "non_funds": sorted(tax_config.non_funds),
            }
        ),
        "study": dict(study),
    }
    document = {**payload, "checksum_sha256": _checksum(payload)}
    return _write_text(path, _canonical_json(document) + "\n")


def load_momentum_report(path: str | Path) -> dict[str, Any]:
    """Load a momentum report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Momentum report")
    if payload.get("report_type") != MOMENTUM_REPORT_TYPE:
        raise BacktestReportError("Momentum report has an unexpected report type.")
    return payload


def load_bootstrap_report(path: str | Path) -> dict[str, Any]:
    """Load a bootstrap report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Bootstrap report")
    if payload.get("report_type") != BOOTSTRAP_REPORT_TYPE:
        raise BacktestReportError("Bootstrap report has an unexpected report type.")
    return payload


def save_signal_report(
    path: str | Path,
    *,
    snapshots: Mapping[str, HistoricalDataSnapshot],
    report: SignalReport,
    strategy_config: AnyStrategyConfig,
    portfolio_config: PortfolioConfig,
    backtest_config: BacktestConfig,
    generated_at: datetime | None = None,
    signal_snapshots: Mapping[str, HistoricalDataSnapshot] | None = None,
) -> Path:
    """Persist a read-only signal report; no order is implied or submitted."""
    if not isinstance(report, SignalReport):
        raise TypeError("report must be a SignalReport.")
    assets = [signal.asset for signal in report.signals]
    if set(snapshots) != set(assets):
        raise ValueError("snapshots must name exactly the report's assets.")
    for snapshot in snapshots.values():
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshots must map to HistoricalDataSnapshot.")
    spec_for_config(strategy_config)
    if not isinstance(portfolio_config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig.")
    if not isinstance(backtest_config, BacktestConfig):
        raise TypeError("backtest_config must be a BacktestConfig.")

    generated_at = generated_at or datetime.now(timezone.utc)
    if not isinstance(generated_at, datetime):
        raise TypeError("generated_at must be a datetime.")

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": SIGNAL_REPORT_TYPE,
        "generated_at": generated_at.isoformat(),
        "as_of": report.as_of.isoformat(),
        "stale": report.stale,
        "misaligned_assets": list(report.misaligned_assets),
        "orders_submitted": False,
        "snapshots": {asset: _snapshot_to_dict(snapshots[asset]) for asset in assets},
        "signal_snapshots": _signal_snapshots_to_dict(
            signal_snapshots,
            tuple(signal.asset for signal in report.signals if signal.proxied),
        ),
        "strategy_config": _strategy_config_to_dict(strategy_config),
        "portfolio_config": {
            "weights": portfolio_config.target_weights(assets),
            "rebalance_tolerance": portfolio_config.rebalance_tolerance,
        },
        "backtest_config": _backtest_config_to_dict(backtest_config),
        "invested_weight": report.invested_weight,
        "signals": [
            {
                "asset": signal.asset,
                "invested": signal.invested,
                "state_since": (
                    None
                    if signal.state_since is None
                    else signal.state_since.isoformat()
                ),
                "state_since_is_lower_bound": signal.state_since_is_lower_bound,
                "last_signal": signal.last_signal,
                "proxied": signal.proxied,
                "last_close": signal.last_close,
                "target_weight": signal.target_weight,
                "indicators": dict(signal.indicators),
            }
            for signal in report.signals
        ],
        "equity": report.equity,
        "estimated_orders": [
            {
                "asset": order.asset,
                "side": order.side,
                "quantity": order.quantity,
                "estimated_price": order.estimated_price,
                "estimated_notional": order.estimated_notional,
                "reason": order.reason,
                "stop_price": order.stop_price,
            }
            for order in report.orders
        ],
        "awaiting_buy": list(report.awaiting_buy),
    }
    document = {
        **payload,
        "checksum_sha256": _checksum(payload),
    }
    return _write_text(path, _canonical_json(document) + "\n")


def load_signal_report(path: str | Path) -> dict[str, Any]:
    """Load a signal report only if it verifies and has the right type."""
    payload = _load_verified_report(path, "Signal report")
    if payload.get("report_type") != SIGNAL_REPORT_TYPE:
        raise BacktestReportError("Signal report has an unexpected report type.")
    return payload


def _signal_snapshots_to_dict(
    signal_snapshots: Mapping[str, HistoricalDataSnapshot] | None,
    proxied_assets: tuple[str, ...],
) -> dict[str, Any]:
    signal_snapshots = dict(signal_snapshots or {})
    if set(signal_snapshots) != set(proxied_assets):
        raise ValueError("signal_snapshots must name exactly the proxied assets.")
    for snapshot in signal_snapshots.values():
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("signal_snapshots must map to HistoricalDataSnapshot.")
    return {
        asset: _snapshot_to_dict(signal_snapshots[asset]) for asset in proxied_assets
    }


def _portfolio_run_to_dict(run: PortfolioRun) -> dict[str, Any]:
    return {
        "initial_capital": run.initial_capital,
        "final_capital": run.final_capital,
        "total_return_pct": run.total_return_pct,
        "annual_return_pct": run.annual_return_pct,
        "max_drawdown_pct": run.max_drawdown_pct,
        "sharpe_ratio": run.sharpe_ratio,
        "average_exposure_pct": run.average_exposure_pct,
        "fees_paid": run.fees_paid,
        "taxes_paid": run.taxes_paid,
        "liquidation_tax": run.liquidation_tax,
        "after_tax_final_capital": run.after_tax_final_capital,
        "after_tax_annual_return_pct": run.after_tax_annual_return_pct,
        "contributed": run.contributed,
        "money_weighted_return_pct": run.money_weighted_return_pct,
        "fill_count": len(run.fills),
        "final_quantities": dict(run.final_quantities),
        "fills": [
            {
                "timestamp": fill.timestamp.isoformat(),
                "asset": fill.asset,
                "side": fill.side,
                "quantity": fill.quantity,
                "price": fill.price,
                "fee": fill.fee,
                "reason": fill.reason,
            }
            for fill in run.fills
        ],
        "equity_curve": list(run.equity_curve),
        "exposure_curve": list(run.exposure_curve),
    }


def _latest_config(result: WalkForwardResult) -> dict[str, Any] | None:
    selected = [w.best_config for w in result.windows if w.best_config is not None]
    return _strategy_config_to_dict(selected[-1]) if selected else None


REPORT_SELECTIONS = ("latest", "most_common")


def load_report(path: str | Path) -> dict[str, Any]:
    """Load any verified report: backtest, optimization or walk-forward."""
    payload = _load_verified_report(path, "Report")
    report_type = payload.get("report_type")
    if report_type not in (
        None,
        OPTIMIZATION_REPORT_TYPE,
        WALK_FORWARD_REPORT_TYPE,
        COMPARISON_REPORT_TYPE,
        PORTFOLIO_REPORT_TYPE,
        SIGNAL_REPORT_TYPE,
        BOOTSTRAP_REPORT_TYPE,
    ):
        raise BacktestReportError(f"Unknown report type {report_type!r}.")
    return payload


def strategy_config_from_report(
    report: dict[str, Any],
    selection: str = "latest",
    strategy: str | None = None,
) -> AnyStrategyConfig:
    """Return the strategy configuration a verified report recommends.

    - backtest report: the configuration that was backtested;
    - optimization report: the best configuration;
    - walk-forward report: the configuration chosen in the most recent
      window ("latest", what a re-optimization today would most likely
      pick) or the one chosen most often ("most_common");
    - comparison report: the latest configuration of ``strategy``, or of the
      top-ranked strategy when ``strategy`` is None;
    - portfolio and signal reports: the configuration applied to every
      asset.
    """
    if selection not in REPORT_SELECTIONS:
        raise ValueError(f"selection must be one of {list(REPORT_SELECTIONS)}.")

    report_type = report.get("report_type")
    if report_type in (
        None,
        PORTFOLIO_REPORT_TYPE,
        SIGNAL_REPORT_TYPE,
        BOOTSTRAP_REPORT_TYPE,
    ):
        data = report.get("strategy_config")
    elif report_type == OPTIMIZATION_REPORT_TYPE:
        data = report.get("best_config")
    elif report_type == WALK_FORWARD_REPORT_TYPE:
        if selection == "most_common":
            data = report.get("parameter_stability", {}).get("most_common_config")
        else:
            selected = [
                window.get("best_config")
                for window in report.get("windows", [])
                if window.get("best_config") is not None
            ]
            data = selected[-1] if selected else None
    elif report_type == COMPARISON_REPORT_TYPE:
        if selection != "latest":
            raise ValueError("Comparison reports only record the latest selection.")
        ranking = report.get("ranking") or []
        name = strategy or (ranking[0] if ranking else None)
        entry = report.get("strategies", {}).get(name)
        if entry is None:
            raise BacktestReportError(f"The report has no strategy {name!r}.")
        data = entry.get("latest_config")
    else:
        raise BacktestReportError(f"Unknown report type {report_type!r}.")

    if data is None:
        raise BacktestReportError(
            "The report contains no selected strategy configuration."
        )

    try:
        return strategy_config_from_dict(data)
    except (TypeError, ValueError) as exc:
        raise BacktestReportError(
            f"The report's strategy configuration is invalid: {exc}"
        ) from exc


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


def _parameter_grid_to_dict(parameter_grid: AnyParameterGrid) -> dict[str, Any]:
    return parameter_grid_to_dict(parameter_grid)


def _walk_forward_config_to_dict(config: WalkForwardConfig) -> dict[str, Any]:
    return {
        "train_bars": config.train_bars,
        "test_bars": config.test_bars,
        "anchored": config.anchored,
        "objective": config.objective.value,
        "min_train_trades": config.min_train_trades,
        "max_candidates": config.max_candidates,
        "max_windows": config.max_windows,
    }


def _stability_to_dict(stability: ParameterStability) -> dict[str, Any]:
    return {
        "windows": stability.windows,
        "windows_with_selection": stability.windows_with_selection,
        "distinct_configs": stability.distinct_configs,
        "most_common_config": (
            None
            if stability.most_common_config is None
            else _strategy_config_to_dict(stability.most_common_config)
        ),
        "most_common_count": stability.most_common_count,
    }


def _summary_to_dict(summary: BacktestSummary) -> dict[str, Any]:
    return {
        "total_return_pct": summary.total_return_pct,
        "max_drawdown_pct": summary.max_drawdown_pct,
        "sharpe_ratio": summary.sharpe_ratio,
        "win_rate_pct": summary.win_rate_pct,
        "total_trades": summary.total_trades,
    }


def _strategy_config_to_dict(
    strategy_config: AnyStrategyConfig,
) -> dict[str, Any]:
    return strategy_config_to_dict(strategy_config)


def _backtest_config_to_dict(backtest_config: BacktestConfig) -> dict[str, Any]:
    return {
        "initial_capital": backtest_config.initial_capital,
        "fee_rate": backtest_config.fee_rate,
        "slippage_rate": backtest_config.slippage_rate,
        "max_order_value": backtest_config.max_order_value,
        "max_position_value": backtest_config.max_position_value,
        "stop_loss_pct": backtest_config.stop_loss_pct,
        "cash_rate": backtest_config.cash_rate,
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
