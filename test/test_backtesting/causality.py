"""Test helpers that detect look-ahead bias in strategies and backtests.

The idea: a result that belongs to bar ``t`` may only depend on bars
``0..t``. For a cut point ``k`` we therefore check that

1. the signals computed from ``bars[:k]`` equal the first ``k`` signals of
   the full series, and
2. replacing every bar from ``k`` on with wildly different prices (a
   sawtooth of x3 / x0.25) leaves the first ``k`` signals unchanged.

The same distortion is applied to whole portfolios, where the comparison
has to respect the execution model (see ``test_causality.py``).

Strategies follow ``backtesting.strategies.Strategy``: ``calculate_indicators``
followed by ``generate_signals``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime

from backtesting.models import OHLCVBar, Signal

HIGH_FACTOR = 3.0
LOW_FACTOR = 0.25


def strategy_signals(strategy, bars: Sequence[OHLCVBar]) -> list[str]:
    """The strategy's signal per bar, as plain strings."""
    signals = strategy.generate_signals(strategy.calculate_indicators(list(bars)))
    return [
        signal.value if isinstance(signal, Signal) else str(signal)
        for signal in signals
    ]


def _distorted_bar(bar: OHLCVBar, factor: float, keep_open: bool) -> OHLCVBar:
    if not keep_open:
        return replace(
            bar,
            open=bar.open * factor,
            high=bar.high * factor,
            low=bar.low * factor,
            close=bar.close * factor,
        )
    # The open is kept, the rest of the bar moves; high and low still have
    # to enclose the open for the bar to be valid.
    close = bar.close * factor
    return replace(
        bar,
        high=max(bar.open, bar.high * factor, close),
        low=min(bar.open, bar.low * factor, close),
        close=close,
    )


def distort_from(
    bars: Sequence[OHLCVBar],
    start: int,
    *,
    keep_first_open: bool = False,
) -> list[OHLCVBar]:
    """Bars whose prices from ``start`` on are replaced by a sawtooth.

    With ``keep_first_open`` the open of bar ``start`` stays as it was (only
    its high, low and close change), which models "the future starts after
    this bar's open".
    """
    distorted = list(bars)
    for index in range(start, len(bars)):
        factor = HIGH_FACTOR if (index - start) % 2 == 0 else LOW_FACTOR
        distorted[index] = _distorted_bar(
            bars[index], factor, keep_first_open and index == start
        )
    return distorted


def distort_from_date(
    bars: Sequence[OHLCVBar],
    first_date: date,
) -> list[OHLCVBar]:
    """Distort every bar dated ``first_date`` or later (calendar dates)."""
    start = next(
        (i for i, bar in enumerate(bars) if bar.timestamp.date() >= first_date),
        len(bars),
    )
    return distort_from(bars, start)


def distort_assets_from(
    assets: Mapping[str, Sequence[OHLCVBar]],
    first_timestamp: datetime,
    *,
    keep_first_open: bool = False,
) -> dict[str, list[OHLCVBar]]:
    """Distort every asset's bars from ``first_timestamp`` on."""
    distorted = {}
    for asset, bars in assets.items():
        start = next(
            (i for i, bar in enumerate(bars) if bar.timestamp >= first_timestamp),
            len(bars),
        )
        distorted[asset] = distort_from(bars, start, keep_first_open=keep_first_open)
    return distorted


def default_cut_points(lookback: int, length: int) -> list[int]:
    """Cut points around the warm-up and across the series."""
    points = {
        min(max(lookback, 1), length - 1),
        min(lookback + 1, length - 1),
        length // 4,
        length // 2,
        (3 * length) // 4,
        length - 1,
    }
    return sorted(point for point in points if 0 < point < length)


def assert_strategy_is_causal(
    strategy,
    bars: Sequence[OHLCVBar],
    cut_points: Sequence[int] | None = None,
    *,
    lookback: int = 1,
    name: str | None = None,
) -> None:
    """Fail if any signal or indicator depends on bars after its own bar."""
    bars = list(bars)
    if len(bars) < 2:
        raise ValueError("Causality checks need at least two bars.")
    name = name or type(strategy).__name__

    full_signals = strategy_signals(strategy, bars)
    full_indicators = strategy.calculate_indicators(bars)
    if len(full_signals) != len(bars):
        raise AssertionError(
            f"{name} returned {len(full_signals)} signals for {len(bars)} bars."
        )
    points = (
        list(cut_points)
        if cut_points is not None
        else default_cut_points(lookback, len(bars))
    )

    for k in points:
        truncated = bars[:k]
        _assert_same_prefix(
            name, k, full_signals[:k], strategy_signals(strategy, truncated),
            "truncated input",
        )
        _assert_same_indicators(
            name, k, full_indicators, strategy.calculate_indicators(truncated),
            "truncated input",
        )

        distorted = distort_from(bars, k)
        _assert_same_prefix(
            name, k, full_signals[:k], strategy_signals(strategy, distorted)[:k],
            "altered future bars",
        )
        _assert_same_indicators(
            name, k, full_indicators, strategy.calculate_indicators(distorted),
            "altered future bars",
        )


def _assert_same_prefix(name, k, expected, actual, check) -> None:
    if len(actual) != len(expected):
        raise AssertionError(
            f"{name}: {check} at cut {k} returned {len(actual)} "
            f"signals, expected {len(expected)}."
        )
    for index, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            raise AssertionError(
                f"{name} is not causal: with {check} at cut {k}, "
                f"the signal of bar {index} changed from {want!r} to {got!r}."
            )


def _same_number(a: float, b: float) -> bool:
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _assert_same_indicators(name, k, full, other, check) -> None:
    if list(other.columns) != list(full.columns):
        raise AssertionError(f"{name}: {check} at cut {k} changed the indicator columns.")
    for column in full.columns:
        want = full[column].to_numpy()[:k]
        got = other[column].to_numpy()[:k]
        for index, (a, b) in enumerate(zip(want, got)):
            if not _same_number(a, b):
                raise AssertionError(
                    f"{name} is not causal: with {check} at cut {k}, "
                    f"indicator {column!r} of bar {index} changed from {a!r} to {b!r}."
                )


def assert_same_curve_prefix(label: str, expected, actual, length: int) -> None:
    """The first ``length`` values of two curves must match."""
    if length > len(expected) or length > len(actual):
        raise AssertionError(f"{label}: curves are shorter than {length} values.")
    for index in range(length):
        if not _same_number(expected[index], actual[index]):
            raise AssertionError(
                f"{label} is not causal: value {index} changed from "
                f"{expected[index]!r} to {actual[index]!r}."
            )


def fill_key(fill) -> tuple:
    """A comparable view of a portfolio fill."""
    return (
        fill.timestamp,
        fill.asset,
        fill.side,
        fill.reason,
        round(fill.quantity, 9),
        round(fill.price, 9),
        round(fill.fee, 9),
    )


def assert_same_fills_until(label: str, expected, actual, last: datetime) -> None:
    """Fills up to and including ``last`` must match."""
    want = [fill_key(fill) for fill in expected if fill.timestamp <= last]
    got = [fill_key(fill) for fill in actual if fill.timestamp <= last]
    if want != got:
        first = next(
            (i for i, (a, b) in enumerate(zip(want, got)) if a != b),
            min(len(want), len(got)),
        )
        raise AssertionError(
            f"{label} is not causal: fills up to {last} differ at position "
            f"{first} ({len(want)} expected, {len(got)} found)."
        )
