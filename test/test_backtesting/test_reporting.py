import json
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar, StrategyConfig
from backtesting.reporting import (
    BacktestReportError,
    load_backtest_report,
    save_backtest_report,
)
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot


def make_snapshot() -> HistoricalDataSnapshot:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="AAPL",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(
            OHLCVBar(
                timestamp=start + timedelta(days=index),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=1_000.0,
            )
            for index in range(60)
        ),
    )


def test_report_persists_result_configuration_and_snapshot_identity(tmp_path):
    snapshot = make_snapshot()
    strategy_config = StrategyConfig()
    backtest_config = BacktestConfig(initial_capital=2_500.0)
    result = BacktestEngine(strategy_config, backtest_config).run(
        list(snapshot.bars)
    )

    path = save_backtest_report(
        tmp_path / "aapl-report.json",
        snapshot=snapshot,
        result=result,
        strategy_config=strategy_config,
        backtest_config=backtest_config,
        generated_at=datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    report = load_backtest_report(path)

    assert report["snapshot"]["ticker"] == "AAPL"
    assert report["snapshot"]["checksum_sha256"]
    assert report["backtest_config"]["initial_capital"] == 2_500.0
    assert report["result"]["final_capital"] == pytest.approx(2_500.0)


def test_report_rejects_altered_content(tmp_path):
    snapshot = make_snapshot()
    strategy_config = StrategyConfig()
    backtest_config = BacktestConfig()
    result = BacktestEngine(strategy_config, backtest_config).run(
        list(snapshot.bars)
    )
    path = save_backtest_report(
        tmp_path / "aapl-report.json",
        snapshot=snapshot,
        result=result,
        strategy_config=strategy_config,
        backtest_config=backtest_config,
    )

    document = json.loads(path.read_text(encoding="utf-8"))
    document["result"]["final_capital"] = 99_999.0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(BacktestReportError, match="checksum"):
        load_backtest_report(path)
