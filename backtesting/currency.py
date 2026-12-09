"""Convert price snapshots into another currency with an FX snapshot.

A USD-priced ETF becomes a EUR series by dividing every price by EURUSD
(USD per EUR). Each bar uses the FX close of the same calendar date, or the
latest earlier one when the FX series has no bar that day (holidays), so no
later rate is ever used. Bars before the first FX bar are dropped.

All four prices of a bar are converted with the same rate, which keeps every
candle consistent; volume is left unchanged. The result records the FX
snapshot's ticker and checksum in its source, so a converted snapshot can be
traced back to both inputs.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import replace

from backtesting.models import OHLCVBar
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    snapshot_checksum,
)

OPERATIONS = ("divide", "multiply")


def convert_bars(
    bars: Sequence[OHLCVBar],
    fx_bars: Sequence[OHLCVBar],
    operation: str = "divide",
) -> tuple[OHLCVBar, ...]:
    """Convert ``bars`` with the latest FX close on or before each date."""
    if operation not in OPERATIONS:
        raise ValueError(f"operation must be one of {OPERATIONS}.")
    if not bars or not fx_bars:
        raise ValueError("bars and fx_bars must not be empty.")

    fx_dates = [bar.timestamp.date() for bar in fx_bars]
    if any(later <= earlier for earlier, later in zip(fx_dates, fx_dates[1:])):
        raise ValueError("fx_bars need one bar per date in increasing order.")
    fx_closes = [bar.close for bar in fx_bars]

    converted = []
    for bar in bars:
        index = bisect.bisect_right(fx_dates, bar.timestamp.date()) - 1
        if index < 0:
            continue
        rate = fx_closes[index]
        factor = 1.0 / rate if operation == "divide" else rate
        converted.append(
            OHLCVBar(
                timestamp=bar.timestamp,
                open=bar.open * factor,
                high=bar.high * factor,
                low=bar.low * factor,
                close=bar.close * factor,
                volume=bar.volume,
            )
        )
    if not converted:
        raise ValueError("The FX series starts after the last bar to convert.")
    return tuple(converted)


def convert_snapshot(
    snapshot: HistoricalDataSnapshot,
    fx_snapshot: HistoricalDataSnapshot,
    currency: str,
    operation: str = "divide",
) -> HistoricalDataSnapshot:
    """Return ``snapshot`` in ``currency``, named e.g. ``SPY-EUR``."""
    if not isinstance(snapshot, HistoricalDataSnapshot) or not isinstance(
        fx_snapshot, HistoricalDataSnapshot
    ):
        raise TypeError("snapshot and fx_snapshot must be HistoricalDataSnapshot.")
    currency = currency.strip().upper() if isinstance(currency, str) else ""
    if not currency.isalpha():
        raise ValueError("currency must be a code such as EUR.")

    bars = convert_bars(snapshot.bars, fx_snapshot.bars, operation)
    dropped = len(snapshot.bars) - len(bars)
    source = (
        f"{snapshot.metadata.source}; {operation}d by "
        f"{fx_snapshot.metadata.ticker} ({snapshot_checksum(fx_snapshot)})"
    )
    if dropped:
        source += f"; {dropped} bars before the first FX bar dropped"
    metadata: HistoricalDataMetadata = replace(
        snapshot.metadata,
        ticker=f"{snapshot.metadata.ticker}-{currency}",
        source=source,
    )
    return HistoricalDataSnapshot(metadata=metadata, bars=bars)
