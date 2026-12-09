from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd
import yfinance as yf

from backtesting.models import OHLCVBar


class YahooFinanceDataProvider:
    """Downloads and normalizes historical OHLCV data from Yahoo Finance."""

    REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
    # Price adjustment rescales each column separately, so High/Low can end up
    # a rounding error below/above Open or Close. Only such float noise is
    # repaired; real inconsistencies are still rejected by OHLCVBar.
    ADJUSTMENT_TOLERANCE = 1e-9
    # With repair=True, High/Low may be moved onto the candle body by at most
    # this share of the close; larger inconsistencies drop the bar.
    MAX_REPAIR_PCT = 0.01
    # With repair=True, a close that jumps more than SPIKE_PCT away from both
    # neighbouring closes, while those agree within SPIKE_REVERT_PCT, is an
    # isolated bad tick (e.g. Yahoo's EURUSD=X in 2008) and its bar is dropped.
    SPIKE_PCT = 0.05
    SPIKE_REVERT_PCT = 0.02

    def __init__(self) -> None:
        # Counts of the last fetch's repairs: bars dropped, bars whose
        # High/Low were moved onto the candle body, and dropped spikes.
        self.last_repairs = {"dropped": 0, "clamped": 0, "spikes": 0}

    def fetch(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        repair: bool = False,
    ) -> list[OHLCVBar]:
        """Download bars; ``repair`` drops or fixes broken exchange rows.

        Without ``repair`` any missing or inconsistent value is an error.
        With it, rows with missing or non-positive prices are dropped, and a
        High/Low up to ``MAX_REPAIR_PCT`` inside the candle body is moved
        onto it; rows with larger inconsistencies are dropped, and so are
        isolated one-bar spikes (see ``SPIKE_PCT``). The counts are kept in
        ``last_repairs``.
        """
        self.last_repairs = {"dropped": 0, "clamped": 0, "spikes": 0}
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must not be empty.")

        if start is not None and end is None:
            raise ValueError("end must be provided when start is used.")

        if end is not None and start is None:
            raise ValueError("start must be provided when end is used.")

        if start is not None and end is not None and start >= end:
            raise ValueError("start must be earlier than end.")

        download_args: dict[str, Any] = {
            "tickers": ticker.strip().upper(),
            "interval": interval,
            "auto_adjust": True,
            "progress": False,
            "threads": False,
            "multi_level_index": False,
        }

        if start is not None and end is not None:
            download_args["start"] = start
            download_args["end"] = end
        else:
            download_args["period"] = period

        data = yf.download(**download_args)

        if data is None or data.empty:
            raise ValueError(f"No historical data returned for {ticker}.")

        if isinstance(data.columns, pd.MultiIndex):
            if ticker.strip().upper() in data.columns.get_level_values(-1):
                data = data.xs(
                    ticker.strip().upper(),
                    axis=1,
                    level=-1,
                )
            else:
                raise ValueError("Unexpected MultiIndex columns in market data.")

        missing_columns = set(self.REQUIRED_COLUMNS) - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required market data columns: {sorted(missing_columns)}"
            )

        data = data.loc[:, self.REQUIRED_COLUMNS].copy()
        data = data.sort_index()

        if data.index.has_duplicates:
            raise ValueError("Historical data contains duplicate timestamps.")

        if repair:
            prices = data[["Open", "High", "Low", "Close"]]
            usable = ~data.isna().any(axis=1) & (prices > 0).all(axis=1)
            self.last_repairs["dropped"] += int((~usable).sum())
            data = data.loc[usable]
            if data.empty:
                raise ValueError(f"No usable historical data for {ticker}.")

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("Historical data contains missing OHLCV values.")

        bars: list[OHLCVBar] = []

        for timestamp, row in data.iterrows():
            values = {
                column: float(row[column])
                for column in self.REQUIRED_COLUMNS
            }

            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("Historical data contains non-finite values.")

            values = self._repair_rounding(values)
            if repair:
                values = self._repair_candle(values)
                if values is None:
                    self.last_repairs["dropped"] += 1
                    continue
            bar_timestamp = pd.Timestamp(timestamp).to_pydatetime()

            if not isinstance(bar_timestamp, datetime):
                raise TypeError("Invalid timestamp in historical market data.")

            bars.append(
                OHLCVBar(
                    timestamp=bar_timestamp,
                    open=values["Open"],
                    high=values["High"],
                    low=values["Low"],
                    close=values["Close"],
                    volume=values["Volume"],
                )
            )

        if repair:
            bars = self._drop_spikes(bars)

        if not bars:
            raise ValueError(f"No valid historical bars returned for {ticker}.")

        return bars

    def _drop_spikes(self, bars: list[OHLCVBar]) -> list[OHLCVBar]:
        kept = bars[:1]
        for index in range(1, len(bars) - 1):
            # Compare with the last kept bar so a spike cannot hide the next.
            before, bar, after = kept[-1].close, bars[index].close, bars[index + 1].close
            if (
                abs(bar / before - 1) > self.SPIKE_PCT
                and abs(bar / after - 1) > self.SPIKE_PCT
                and abs(after / before - 1) <= self.SPIKE_REVERT_PCT
            ):
                self.last_repairs["spikes"] += 1
                continue
            kept.append(bars[index])
        if len(bars) > 1:
            kept.append(bars[-1])
        return kept

    def _repair_candle(self, values: dict[str, float]) -> dict[str, float] | None:
        body_high = max(values["Open"], values["Close"])
        body_low = min(values["Open"], values["Close"])
        high_gap = max(body_high - values["High"], 0.0)
        low_gap = max(values["Low"] - body_low, 0.0)
        if high_gap == 0 and low_gap == 0:
            return values
        if max(high_gap, low_gap) > self.MAX_REPAIR_PCT * values["Close"]:
            return None
        self.last_repairs["clamped"] += 1
        return {
            **values,
            "High": max(values["High"], body_high),
            "Low": min(values["Low"], body_low),
        }

    @classmethod
    def _repair_rounding(cls, values: dict[str, float]) -> dict[str, float]:
        body_high = max(values["Open"], values["Close"])
        body_low = min(values["Open"], values["Close"])
        tolerance = cls.ADJUSTMENT_TOLERANCE * max(abs(body_high), 1.0)
        repaired = dict(values)

        if body_high - tolerance <= values["High"] < body_high:
            repaired["High"] = body_high

        if body_low < values["Low"] <= body_low + tolerance:
            repaired["Low"] = body_low

        return repaired
