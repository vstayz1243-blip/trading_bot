"""Block bootstrap of a strategy against its benchmark.

A single backtest gives one number per metric; whether a Sharpe ratio of
0.69 against 0.61 is a real edge or luck needs a sense of the spread. This
module resamples the daily returns of the strategy and its benchmark and
recomputes annual return, Sharpe ratio and maximum drawdown on every sample.

- **Paired:** each sample uses the same days for strategy and benchmark, so
  the difference keeps the two series' common market moves.
- **Blocks:** days are drawn in contiguous blocks (circular block
  bootstrap), so trends, volatility clusters and the strategy's long
  invested/cash phases survive inside a block. ``block_bars`` sets their
  length; short blocks understate the uncertainty of a trend follower.
- **Reproducible:** a fixed ``seed`` gives the same intervals every run.

Intervals are percentile intervals. Annual return uses ``periods_per_year``
bars per year (not calendar time), consistently for the point estimate and
every sample. The bootstrap assumes the past return distribution is
representative; it cannot add crises the history does not contain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

METRICS = ("annual_return_pct", "sharpe_ratio", "max_drawdown_pct")
# For these metrics a higher value is better; for drawdown a lower one.
HIGHER_IS_BETTER = {
    "annual_return_pct": True,
    "sharpe_ratio": True,
    "max_drawdown_pct": False,
}
_CHUNK = 250


@dataclass(frozen=True, slots=True)
class BootstrapConfig:
    samples: int = 2000
    block_bars: int = 63
    confidence: float = 0.95
    seed: int = 0
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        for name in ("samples", "block_bars", "periods_per_year"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.samples < 100:
            raise ValueError("samples must be at least 100.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if not (
            isinstance(self.confidence, (int, float))
            and not isinstance(self.confidence, bool)
            and 0.5 <= self.confidence < 1
        ):
            raise ValueError("confidence must be in [0.5, 1).")


@dataclass(frozen=True, slots=True)
class Interval:
    point: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class MetricComparison:
    metric: str
    strategy: Interval
    benchmark: Interval
    # Strategy minus benchmark.
    difference: Interval
    # Share of samples in which the strategy was better on this metric.
    share_strategy_better: float

    @property
    def significant(self) -> bool:
        """True when the difference interval excludes zero."""
        return self.difference.low > 0 or self.difference.high < 0


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    config: BootstrapConfig
    returns: int
    comparisons: tuple[MetricComparison, ...]

    def comparison(self, metric: str) -> MetricComparison:
        for comparison in self.comparisons:
            if comparison.metric == metric:
                return comparison
        raise KeyError(metric)


def returns_from_equity(equity_curve: Sequence[float]) -> np.ndarray:
    equity = np.asarray(equity_curve, dtype=float)
    if equity.ndim != 1 or len(equity) < 3:
        raise ValueError("An equity curve needs at least three values.")
    if not np.all(np.isfinite(equity)) or np.any(equity <= 0):
        raise ValueError("Equity values must be finite and positive.")
    return equity[1:] / equity[:-1] - 1.0


def bootstrap_comparison(
    strategy_equity: Sequence[float],
    benchmark_equity: Sequence[float],
    config: BootstrapConfig | None = None,
) -> BootstrapResult:
    """Paired block bootstrap of two equity curves over the same bars."""
    config = config or BootstrapConfig()
    if not isinstance(config, BootstrapConfig):
        raise TypeError("config must be a BootstrapConfig.")
    strategy = returns_from_equity(strategy_equity)
    benchmark = returns_from_equity(benchmark_equity)
    if len(strategy) != len(benchmark):
        raise ValueError("Both equity curves must cover the same bars.")
    count = len(strategy)
    if config.block_bars >= count:
        raise ValueError("block_bars must be shorter than the return series.")

    rng = np.random.default_rng(config.seed)
    blocks = math.ceil(count / config.block_bars)
    offsets = np.arange(config.block_bars)
    sampled = {name: {"strategy": [], "benchmark": []} for name in METRICS}
    remaining = config.samples
    while remaining:
        size = min(_CHUNK, remaining)
        remaining -= size
        starts = rng.integers(0, count, size=(size, blocks))
        index = (starts[:, :, None] + offsets).reshape(size, -1)[:, :count] % count
        for side, series in (("strategy", strategy), ("benchmark", benchmark)):
            values = _metrics(series[index], config.periods_per_year)
            for name in METRICS:
                sampled[name][side].append(values[name])

    alpha = (1 - config.confidence) / 2
    point_strategy = _metrics(strategy[None, :], config.periods_per_year)
    point_benchmark = _metrics(benchmark[None, :], config.periods_per_year)
    comparisons = []
    for name in METRICS:
        s = np.concatenate(sampled[name]["strategy"])
        b = np.concatenate(sampled[name]["benchmark"])
        difference = s - b
        better = difference > 0 if HIGHER_IS_BETTER[name] else difference < 0
        comparisons.append(
            MetricComparison(
                metric=name,
                strategy=_interval(point_strategy[name][0], s, alpha),
                benchmark=_interval(point_benchmark[name][0], b, alpha),
                difference=_interval(
                    point_strategy[name][0] - point_benchmark[name][0],
                    difference,
                    alpha,
                ),
                share_strategy_better=float(np.mean(better)),
            )
        )
    return BootstrapResult(config=config, returns=count, comparisons=tuple(comparisons))


def _metrics(returns: np.ndarray, periods_per_year: int) -> dict[str, np.ndarray]:
    """Metrics per row of ``returns`` (one row per sample)."""
    growth = np.cumprod(1.0 + returns, axis=1)
    count = returns.shape[1]
    annual = (growth[:, -1] ** (periods_per_year / count) - 1.0) * 100.0
    deviation = returns.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(
            deviation > 1e-12,
            returns.mean(axis=1) / deviation * math.sqrt(periods_per_year),
            0.0,
        )
    path = np.concatenate([np.ones((returns.shape[0], 1)), growth], axis=1)
    peaks = np.maximum.accumulate(path, axis=1)
    drawdown = ((peaks - path) / peaks).max(axis=1) * 100.0
    return {
        "annual_return_pct": annual,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown,
    }


def _interval(point: float, samples: np.ndarray, alpha: float) -> Interval:
    low, high = np.quantile(samples, [alpha, 1 - alpha])
    return Interval(point=float(point), low=float(low), high=float(high))
