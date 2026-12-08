"""Grid search over SMA/RSI strategy parameters with an out-of-sample check.

The historical bars are split chronologically into a training segment and a
later test segment. Every parameter candidate is backtested on the training
segment only; the best candidate is then evaluated once on the unseen test
segment. The test segment never influences the candidate ranking, so the
out-of-sample result is free of look-ahead bias. The training bars warm up
the indicators for the test backtest without being traded or counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from itertools import product

from backtesting.engine import BacktestEngine
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)

MAX_GRID_CANDIDATES = 5_000


class OptimizationObjective(str, Enum):
    SHARPE_RATIO = "sharpe_ratio"
    TOTAL_RETURN = "total_return_pct"


def _validate_values(name: str, values: object, *, integer: bool) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{name} must be a non-empty tuple.")

    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{name} values must be numeric.")

        if integer:
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} values must be positive integers.")
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} values must be finite numbers.")

    if len(set(values)) != len(values):
        raise ValueError(f"{name} values must be unique.")


@dataclass(frozen=True, slots=True)
class ParameterGrid:
    """Candidate values for each StrategyConfig parameter."""

    sma_fast_periods: tuple[int, ...] = (10, 20)
    sma_slow_periods: tuple[int, ...] = (50,)
    rsi_periods: tuple[int, ...] = (14,)
    rsi_entry_levels: tuple[float, ...] = (30.0,)
    rsi_exit_levels: tuple[float, ...] = (70.0,)

    def __post_init__(self) -> None:
        _validate_values("sma_fast_periods", self.sma_fast_periods, integer=True)
        _validate_values("sma_slow_periods", self.sma_slow_periods, integer=True)
        _validate_values("rsi_periods", self.rsi_periods, integer=True)
        _validate_values("rsi_entry_levels", self.rsi_entry_levels, integer=False)
        _validate_values("rsi_exit_levels", self.rsi_exit_levels, integer=False)

        if not self.candidates():
            raise ValueError("The parameter grid contains no valid strategy.")

    def candidates(self) -> tuple[StrategyConfig, ...]:
        """Return all valid combinations in a deterministic order.

        Combinations that violate StrategyConfig invariants (for example a
        fast SMA that is not shorter than the slow SMA) are skipped.
        """
        combinations = product(
            self.sma_fast_periods,
            self.sma_slow_periods,
            self.rsi_periods,
            self.rsi_entry_levels,
            self.rsi_exit_levels,
        )
        configs: list[StrategyConfig] = []

        for fast, slow, rsi, entry, exit_level in combinations:
            if fast >= slow or not 0 < entry < exit_level < 100:
                continue
            configs.append(
                StrategyConfig(
                    sma_fast_period=fast,
                    sma_slow_period=slow,
                    rsi_period=rsi,
                    rsi_entry_level=float(entry),
                    rsi_exit_level=float(exit_level),
                )
            )

        return tuple(configs)


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    objective: OptimizationObjective = OptimizationObjective.SHARPE_RATIO
    train_fraction: float = 0.7
    min_train_trades: int = 1
    max_candidates: int = MAX_GRID_CANDIDATES

    def __post_init__(self) -> None:
        if not isinstance(self.objective, OptimizationObjective):
            raise ValueError("objective must be an OptimizationObjective.")

        if (
            isinstance(self.train_fraction, bool)
            or not isinstance(self.train_fraction, (int, float))
            or not 0 < self.train_fraction < 1
        ):
            raise ValueError("train_fraction must be between 0 and 1.")

        if (
            isinstance(self.min_train_trades, bool)
            or not isinstance(self.min_train_trades, int)
            or self.min_train_trades < 0
        ):
            raise ValueError("min_train_trades must be a non-negative integer.")

        if (
            isinstance(self.max_candidates, bool)
            or not isinstance(self.max_candidates, int)
            or not 1 <= self.max_candidates <= MAX_GRID_CANDIDATES
        ):
            raise ValueError(
                f"max_candidates must be between 1 and {MAX_GRID_CANDIDATES}."
            )


@dataclass(frozen=True, slots=True)
class BacktestSummary:
    """Scalar metrics of one backtest, without trades or the equity curve."""

    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    win_rate_pct: float
    total_trades: int

    @classmethod
    def from_result(cls, result: BacktestResult) -> BacktestSummary:
        return cls(
            total_return_pct=result.total_return_pct,
            max_drawdown_pct=result.max_drawdown_pct,
            sharpe_ratio=result.sharpe_ratio,
            win_rate_pct=result.win_rate_pct,
            total_trades=result.total_trades,
        )

    def score(self, objective: OptimizationObjective) -> float:
        return float(getattr(self, objective.value))


@dataclass(frozen=True, slots=True)
class CandidateScore:
    strategy_config: StrategyConfig
    train_summary: BacktestSummary
    score: float
    eligible: bool


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    objective: OptimizationObjective
    train_bars: int
    test_bars: int
    train_end: datetime
    test_start: datetime
    candidates: tuple[CandidateScore, ...] = field(default_factory=tuple)
    best_config: StrategyConfig | None = None
    out_of_sample_result: BacktestResult | None = None

    @property
    def best_candidate(self) -> CandidateScore | None:
        if self.best_config is None:
            return None
        return self.candidates[0]


def split_bars(
    bars: Sequence[OHLCVBar],
    train_fraction: float,
) -> tuple[tuple[OHLCVBar, ...], tuple[OHLCVBar, ...]]:
    """Split bars chronologically; the test segment strictly follows training."""
    if len(bars) < 2:
        raise ValueError("At least two bars are required for a train/test split.")

    split_index = int(len(bars) * train_fraction)
    split_index = min(max(split_index, 1), len(bars) - 1)

    return tuple(bars[:split_index]), tuple(bars[split_index:])


def _ranking_key(candidate: CandidateScore) -> tuple[bool, float]:
    # Eligible candidates first, then by descending score. Python's stable
    # sort keeps grid order for ties, which makes the ranking deterministic.
    return (not candidate.eligible, -candidate.score)


def validate_candidate_count(
    parameter_grid: ParameterGrid,
    max_candidates: int,
) -> tuple[StrategyConfig, ...]:
    """Return the grid's candidates, rejecting grids above the limit."""
    if not isinstance(parameter_grid, ParameterGrid):
        raise TypeError("parameter_grid must be a ParameterGrid instance.")

    candidates = parameter_grid.candidates()
    if len(candidates) > max_candidates:
        raise ValueError(
            f"The parameter grid has {len(candidates)} candidates; "
            f"the limit is {max_candidates}."
        )
    return candidates


def rank_candidates(
    train_bars: Sequence[OHLCVBar],
    candidates: Sequence[StrategyConfig],
    *,
    backtest_config: BacktestConfig,
    objective: OptimizationObjective,
    min_train_trades: int,
) -> tuple[CandidateScore, ...]:
    """Backtest every candidate on training bars and rank them by objective.

    Only ``train_bars`` are used, so callers control which data can
    influence the ranking.
    """
    scores: list[CandidateScore] = []
    for strategy_config in candidates:
        engine = BacktestEngine(
            strategy_config=strategy_config,
            backtest_config=backtest_config,
        )
        summary = BacktestSummary.from_result(engine.run(list(train_bars)))
        score = summary.score(objective)
        scores.append(
            CandidateScore(
                strategy_config=strategy_config,
                train_summary=summary,
                score=score,
                eligible=(
                    summary.total_trades >= min_train_trades
                    and math.isfinite(score)
                ),
            )
        )

    return tuple(sorted(scores, key=_ranking_key))


def run_grid_search(
    bars: Sequence[OHLCVBar],
    parameter_grid: ParameterGrid,
    backtest_config: BacktestConfig | None = None,
    optimization_config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Rank grid candidates on the training segment and test the best one."""
    optimization_config = optimization_config or OptimizationConfig()
    backtest_config = backtest_config or BacktestConfig()
    objective = optimization_config.objective
    candidates = validate_candidate_count(
        parameter_grid,
        optimization_config.max_candidates,
    )

    train_bars, test_bars = split_bars(bars, optimization_config.train_fraction)
    ranked = rank_candidates(
        train_bars,
        candidates,
        backtest_config=backtest_config,
        objective=objective,
        min_train_trades=optimization_config.min_train_trades,
    )

    best_config = None
    out_of_sample_result = None
    if ranked and ranked[0].eligible:
        best_config = ranked[0].strategy_config
        out_of_sample_result = BacktestEngine(
            strategy_config=best_config,
            backtest_config=backtest_config,
        ).run(list(train_bars + test_bars), warmup_bars=len(train_bars))

    return OptimizationResult(
        objective=objective,
        train_bars=len(train_bars),
        test_bars=len(test_bars),
        train_end=train_bars[-1].timestamp,
        test_start=test_bars[0].timestamp,
        candidates=ranked,
        best_config=best_config,
        out_of_sample_result=out_of_sample_result,
    )
