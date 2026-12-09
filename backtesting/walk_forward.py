"""Walk-forward optimization of SMA/RSI strategy parameters.

The bars are divided into consecutive windows. In each window the grid is
ranked on a training segment only, and the best candidate is backtested on
the test segment that immediately follows it. Test segments never overlap
and always lie after their training data, so every out-of-sample bar is
evaluated with parameters chosen without knowledge of that bar.

Each test backtest is warmed up with its window's training bars: they feed
the indicators but are never traded or counted, so long indicator windows
can still trade from the first test bar. Likewise, each training segment is
warmed up with up to ``lookback_bars`` of the grid's longest indicator taken
from the bars before it (none exist before the first window), so every
candidate is scored on the full training segment.

The test segments are chained into one out-of-sample equity curve: each
window starts with the capital the previous window ended with. A position
still open at the end of a window is handed to the next window and kept
until that window's strategy exits it, as a continuously running bot would;
it is not sold and rebought at the boundary. Until then it is marked at its
estimated liquidation value (close minus slippage and the exit fee). A
window without an eligible candidate stays in cash, earning ``cash_rate``: a
position handed to it is valued at that liquidation value and treated as
sold.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime

from backtesting.benchmark import run_buy_and_hold
from backtesting.engine import BacktestEngine
from backtesting.metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_total_return,
    calculate_win_rate,
)
from backtesting.models import (
    BacktestConfig,
    BacktestResult,
    OHLCVBar,
    StrategyConfig,
)
from backtesting.optimization import (
    MAX_GRID_CANDIDATES,
    BacktestSummary,
    CandidateScore,
    OptimizationObjective,
    AnyParameterGrid,
    rank_candidates,
    validate_candidate_count,
)

MAX_WALK_FORWARD_WINDOWS = 200


def _positive_int(name: str, value: object, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Window sizes are counted in bars, independent of the bar interval."""

    train_bars: int = 252
    test_bars: int = 63
    anchored: bool = False
    objective: OptimizationObjective = OptimizationObjective.SHARPE_RATIO
    min_train_trades: int = 1
    max_candidates: int = MAX_GRID_CANDIDATES
    max_windows: int = MAX_WALK_FORWARD_WINDOWS

    def __post_init__(self) -> None:
        _positive_int("train_bars", self.train_bars, minimum=2)
        _positive_int("test_bars", self.test_bars)
        _positive_int("min_train_trades", self.min_train_trades, minimum=0)

        if not isinstance(self.anchored, bool):
            raise ValueError("anchored must be a bool.")

        if not isinstance(self.objective, OptimizationObjective):
            raise ValueError("objective must be an OptimizationObjective.")

        _positive_int("max_candidates", self.max_candidates)
        if self.max_candidates > MAX_GRID_CANDIDATES:
            raise ValueError(
                f"max_candidates must be between 1 and {MAX_GRID_CANDIDATES}."
            )

        _positive_int("max_windows", self.max_windows)
        if self.max_windows > MAX_WALK_FORWARD_WINDOWS:
            raise ValueError(
                f"max_windows must be between 1 and {MAX_WALK_FORWARD_WINDOWS}."
            )


@dataclass(frozen=True, slots=True)
class WindowBounds:
    """Half-open bar index ranges [start, end) of one window."""

    train_start: int
    train_end: int
    test_start: int
    test_end: int


def build_windows(bar_count: int, config: WalkForwardConfig) -> tuple[WindowBounds, ...]:
    """Return consecutive, non-overlapping test windows that fit completely."""
    windows: list[WindowBounds] = []
    test_start = config.train_bars

    while test_start + config.test_bars <= bar_count:
        windows.append(
            WindowBounds(
                train_start=0 if config.anchored else test_start - config.train_bars,
                train_end=test_start,
                test_start=test_start,
                test_end=test_start + config.test_bars,
            )
        )
        test_start += config.test_bars

    if not windows:
        raise ValueError(
            f"{bar_count} bars are not enough for one walk-forward window "
            f"({config.train_bars} training + {config.test_bars} test bars)."
        )

    if len(windows) > config.max_windows:
        raise ValueError(
            f"The data yields {len(windows)} walk-forward windows; "
            f"the limit is {config.max_windows}."
        )

    return tuple(windows)


@dataclass(frozen=True, slots=True)
class WalkForwardWindow:
    index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    train_bars: int
    test_bars: int
    starting_capital: float
    ending_capital: float
    best_candidate: CandidateScore | None = None
    test_result: BacktestResult | None = None

    @property
    def best_config(self) -> StrategyConfig | None:
        if self.best_candidate is None:
            return None
        return self.best_candidate.strategy_config


@dataclass(frozen=True, slots=True)
class ParameterStability:
    windows: int
    windows_with_selection: int
    distinct_configs: int
    most_common_config: StrategyConfig | None
    most_common_count: int


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    objective: OptimizationObjective
    windows: tuple[WalkForwardWindow, ...]
    summary: BacktestSummary
    benchmark: BacktestSummary
    stability: ParameterStability
    equity_curve: tuple[float, ...] = field(default_factory=tuple)
    benchmark_equity_curve: tuple[float, ...] = field(default_factory=tuple)

    @property
    def excess_return_pct(self) -> float:
        """Out-of-sample return minus the buy-and-hold return, in points."""
        return self.summary.total_return_pct - self.benchmark.total_return_pct


def _stability(windows: Sequence[WalkForwardWindow]) -> ParameterStability:
    selected = [w.best_config for w in windows if w.best_config is not None]
    counts = Counter(selected)

    most_common_config = None
    most_common_count = 0
    if counts:
        # Ties go to the configuration chosen first, which is deterministic.
        most_common_count = max(counts.values())
        most_common_config = next(
            config for config in selected if counts[config] == most_common_count
        )

    return ParameterStability(
        windows=len(windows),
        windows_with_selection=len(selected),
        distinct_configs=len(counts),
        most_common_config=most_common_config,
        most_common_count=most_common_count,
    )


def run_walk_forward(
    bars: Sequence[OHLCVBar],
    parameter_grid: AnyParameterGrid,
    backtest_config: BacktestConfig | None = None,
    walk_forward_config: WalkForwardConfig | None = None,
) -> WalkForwardResult:
    """Run a walk-forward optimization and compare it with buy-and-hold."""
    config = walk_forward_config or WalkForwardConfig()
    backtest_config = backtest_config or BacktestConfig()
    candidates = validate_candidate_count(parameter_grid, config.max_candidates)
    bounds = build_windows(len(bars), config)
    lookback = max(candidate.lookback_bars for candidate in candidates)

    capital = float(backtest_config.initial_capital)
    carried_position = None
    equity_curve: list[float] = []
    all_trades = []
    windows: list[WalkForwardWindow] = []

    for index, window in enumerate(bounds):
        train = bars[window.train_start:window.train_end]
        test = bars[window.test_start:window.test_end]
        # The training bars precede the test window and warm up the
        # indicators, so the chosen parameters can trade from the first
        # test bar. Nothing is traded or counted on them.
        test_with_warmup = bars[window.train_start:window.test_end]
        warmup_bars = window.test_start - window.train_start
        train_warmup_start = max(0, window.train_start - lookback)
        ranked = rank_candidates(
            bars[train_warmup_start:window.train_end],
            candidates,
            backtest_config=backtest_config,
            objective=config.objective,
            min_train_trades=config.min_train_trades,
            warmup_bars=window.train_start - train_warmup_start,
        )

        starting_capital = capital
        best_candidate = ranked[0] if ranked and ranked[0].eligible else None
        test_result = None

        if best_candidate is not None and capital > 0:
            test_result = BacktestEngine(
                strategy_config=best_candidate.strategy_config,
                backtest_config=replace(backtest_config, initial_capital=capital),
            ).run(
                list(test_with_warmup),
                warmup_bars=warmup_bars,
                initial_position=carried_position,
            )
            equity_curve.extend(test_result.equity_curve)
            all_trades.extend(test_result.trades)
            capital = test_result.final_capital
            carried_position = test_result.open_position
        else:
            carried_position = None
            # Idle windows hold cash, which earns cash_rate from the previous
            # window's last close on.
            previous = bars[window.test_start - 1] if window.test_start else test[0]
            for bar in test:
                capital *= backtest_config.cash_growth(previous.timestamp, bar.timestamp)
                equity_curve.append(capital)
                previous = bar

        windows.append(
            WalkForwardWindow(
                index=index,
                train_start=train[0].timestamp,
                train_end=train[-1].timestamp,
                test_start=test[0].timestamp,
                test_end=test[-1].timestamp,
                train_bars=len(train),
                test_bars=len(test),
                starting_capital=starting_capital,
                ending_capital=capital,
                best_candidate=best_candidate,
                test_result=test_result,
            )
        )

    initial_capital = float(backtest_config.initial_capital)
    summary = BacktestSummary(
        total_return_pct=calculate_total_return(initial_capital, capital),
        max_drawdown_pct=calculate_max_drawdown(equity_curve),
        sharpe_ratio=calculate_sharpe_ratio(equity_curve),
        win_rate_pct=calculate_win_rate(all_trades),
        total_trades=len(all_trades),
    )

    benchmark_result = run_buy_and_hold(
        bars[bounds[0].test_start:bounds[-1].test_end],
        backtest_config,
    )

    return WalkForwardResult(
        objective=config.objective,
        windows=tuple(windows),
        summary=summary,
        benchmark=BacktestSummary.from_result(benchmark_result),
        stability=_stability(windows),
        equity_curve=tuple(equity_curve),
        benchmark_equity_curve=benchmark_result.equity_curve,
    )
