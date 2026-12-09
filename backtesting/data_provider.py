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

    def fetch(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> list[OHLCVBar]:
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

        if not bars:
            raise ValueError(f"No valid historical bars returned for {ticker}.")

        return bars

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
