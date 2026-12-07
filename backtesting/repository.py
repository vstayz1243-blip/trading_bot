from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backtesting.models import BacktestConfig, BacktestResult, StrategyConfig
from backtesting.reporting import load_backtest_report, save_backtest_report
from backtesting.snapshots import HistoricalDataSnapshot


class BacktestReportRepository:
    """Manage persisted backtest reports in a dedicated directory."""

    def __init__(self, report_dir: str | Path) -> None:
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        *,
        snapshot: HistoricalDataSnapshot,
        result: BacktestResult,
        strategy_config: StrategyConfig,
        backtest_config: BacktestConfig,
        generated_at: datetime | None = None,
    ) -> Path:
        """Save a report using a ticker-and-timestamp based filename."""
        if not isinstance(snapshot, HistoricalDataSnapshot):
            raise TypeError("snapshot must be a HistoricalDataSnapshot.")

        timestamp = generated_at or datetime.now(timezone.utc)
        if not isinstance(timestamp, datetime):
            raise TypeError("generated_at must be a datetime.")

        ticker = snapshot.metadata.ticker.strip()
        safe_ticker = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker).strip("._-")
        if not safe_ticker:
            raise ValueError("Snapshot ticker cannot produce a valid report filename.")

        if timestamp.tzinfo is not None and timestamp.utcoffset() is not None:
            timestamp = timestamp.astimezone(timezone.utc)
            timestamp_text = timestamp.strftime("%Y%m%dT%H%M%S%fZ")
        else:
            timestamp_text = timestamp.strftime("%Y%m%dT%H%M%S%f")

        base_name = f"{safe_ticker}_{timestamp_text}"
        destination = self.report_dir / f"{base_name}.json"
        suffix = 1
        while destination.exists():
            destination = self.report_dir / f"{base_name}_{suffix}.json"
            suffix += 1

        return save_backtest_report(
            destination,
            snapshot=snapshot,
            result=result,
            strategy_config=strategy_config,
            backtest_config=backtest_config,
            generated_at=timestamp,
        )

    def load(self, path: str | Path) -> dict[str, Any]:
        """Load and integrity-check a report inside this repository."""
        report_path = Path(path)
        if not report_path.is_absolute():
            report_path = self.report_dir / report_path

        repository_root = self.report_dir.resolve()
        resolved_path = report_path.resolve()

        if not resolved_path.is_relative_to(repository_root):
            raise ValueError("Report path must be inside the repository directory.")

        return load_backtest_report(resolved_path)

    def list_reports(self) -> list[Path]:
        """Return JSON report paths in deterministic filename order."""
        return sorted(self.report_dir.glob("*.json"))

    def find_by_ticker(self, ticker: str) -> list[Path]:
        """Return report paths matching a ticker, case-insensitively."""
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("ticker must be a non-empty string.")

        expected_ticker = ticker.strip().casefold()
        matches: list[Path] = []

        for path in self.list_reports():
            report = self.load(path)
            report_ticker = report.get("snapshot", {}).get("ticker")
            if (
                isinstance(report_ticker, str)
                and report_ticker.casefold() == expected_ticker
            ):
                matches.append(path)

        return matches
