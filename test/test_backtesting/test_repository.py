from datetime import datetime, timedelta, timezone

import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig
from backtesting.reporting import BacktestReportError
from backtesting.repository import BacktestReportRepository
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot


def make_snapshot(ticker: str = "AAPL") -> HistoricalDataSnapshot:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    bars = tuple(
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1_000.0,
        )
        for index in range(60)
    )
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval="1d",
            source="repository-test",
            captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=bars,
    )


def save_report(
    repository: BacktestReportRepository,
    ticker: str = "AAPL",
    generated_at: datetime | None = None,
):
    snapshot = make_snapshot(ticker)
    strategy_config = StrategyConfig()
    backtest_config = BacktestConfig()
    result = BacktestEngine(strategy_config, backtest_config).run(
        list(snapshot.bars)
    )
    return repository.save(
        snapshot=snapshot,
        result=result,
        strategy_config=strategy_config,
        backtest_config=backtest_config,
        generated_at=generated_at,
    )


def test_repository_saves_report_with_ticker_and_timestamp_filename(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")
    generated_at = datetime(2025, 2, 2, 12, 30, tzinfo=timezone.utc)

    path = save_report(repository, generated_at=generated_at)

    assert path.parent == repository.report_dir
    assert path.name == "AAPL_20250202T123000000000Z.json"
    assert repository.load(path)["snapshot"]["ticker"] == "AAPL"


def test_repository_avoids_overwriting_existing_report(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")
    generated_at = datetime(2025, 2, 2, tzinfo=timezone.utc)

    first_path = save_report(repository, generated_at=generated_at)
    second_path = save_report(repository, generated_at=generated_at)

    assert first_path != second_path
    assert first_path.exists()
    assert second_path.exists()
    assert second_path.name == "AAPL_20250202T000000000000Z_1.json"


def test_repository_lists_reports_in_filename_order(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")

    later = save_report(
        repository,
        generated_at=datetime(2025, 2, 3, tzinfo=timezone.utc),
    )
    earlier = save_report(
        repository,
        generated_at=datetime(2025, 2, 2, tzinfo=timezone.utc),
    )

    assert repository.list_reports() == sorted([earlier, later])


def test_repository_finds_reports_by_ticker_case_insensitively(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")
    aapl_path = save_report(
        repository,
        "AAPL",
        datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    save_report(
        repository,
        "MSFT",
        datetime(2025, 2, 3, tzinfo=timezone.utc),
    )

    assert repository.find_by_ticker("aapl") == [aapl_path]


def test_repository_rejects_empty_ticker_search(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")

    with pytest.raises(ValueError, match="non-empty"):
        repository.find_by_ticker(" ")


def test_repository_rejects_paths_outside_repository(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")
    outside_path = tmp_path / "outside.json"
    outside_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="inside the repository"):
        repository.load(outside_path)


def test_repository_finds_reports_only_after_integrity_check(tmp_path):
    repository = BacktestReportRepository(tmp_path / "reports")
    path = save_report(repository)

    content = path.read_text(encoding="utf-8")
    path.write_text(content.replace('"ticker":"AAPL"', '"ticker":"MSFT"'), encoding="utf-8")

    with pytest.raises(BacktestReportError, match="checksum"):
        repository.find_by_ticker("AAPL")
