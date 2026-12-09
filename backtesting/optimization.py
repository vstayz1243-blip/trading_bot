"""Grid search over strategy parameters with an out-of-sample check.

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

from backtesting.engine import BacktestEngine
from backtesting.grids import (  # re-exported for backwards compatibility
    PARAMETER_GRID_TYPES,
    AnyParameterGrid,
    ParameterGrid,
    TrendParameterGrid,
)
from backtesting.strategies import spec_for_grid
from backtesting.models import (
    AnyStrategyConfig,
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)

MAX_GRID_CANDIDATES = 5_000


class OptimizationObjective(str, Enum):
    SHARPE_RATIO = "sharpe_ratio"
    TOTAL_RETURN = "total_return_pct"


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
    strategy_config: AnyStrategyConfig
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
    best_config: AnyStrategyConfig | None = None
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
    parameter_grid: AnyParameterGrid,
    max_candidates: int,
) -> tuple[AnyStrategyConfig, ...]:
    """Return the grid's candidates, rejecting grids above the limit."""
    spec_for_grid(parameter_grid)

    candidates = parameter_grid.candidates()
    if len(candidates) > max_candidates:
        raise ValueError(
            f"The parameter grid has {len(candidates)} candidates; "
            f"the limit is {max_candidates}."
        )
    return candidates


def rank_candidates(
    train_bars: Sequence[OHLCVBar],
    candidates: Sequence[AnyStrategyConfig],
    *,
    backtest_config: BacktestConfig,
    objective: OptimizationObjective,
    min_train_trades: int,
    warmup_bars: int = 0,
) -> tuple[CandidateScore, ...]:
    """Backtest every candidate on training bars and rank them by objective.

    Only ``train_bars`` are used, so callers control which data can
    influence the ranking. The first ``warmup_bars`` of them only feed the
    indicators and are neither traded nor scored.

    A position still open at the end of training counts as a trade for
    ``min_train_trades``: a trend follower that stays invested through a
    whole uptrend has acted on its signal, even though it closed nothing.
    """
    scores: list[CandidateScore] = []
    for strategy_config in candidates:
        engine = BacktestEngine(
            strategy_config=strategy_config,
            backtest_config=backtest_config,
        )
        result = engine.run(list(train_bars), warmup_bars=warmup_bars)
        summary = BacktestSummary.from_result(result)
        score = summary.score(objective)
        traded = summary.total_trades + (result.open_position is not None)
        scores.append(
            CandidateScore(
                strategy_config=strategy_config,
                train_summary=summary,
                score=score,
                eligible=traded >= min_train_trades and math.isfinite(score),
            )
        )

    return tuple(sorted(scores, key=_ranking_key))


def run_grid_search(
    bars: Sequence[OHLCVBar],
    parameter_grid: AnyParameterGrid,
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
