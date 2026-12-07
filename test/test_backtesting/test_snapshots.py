import json
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.models import OHLCVBar
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    HistoricalSnapshotError,
    load_csv_snapshot,
    load_json_snapshot,
    save_csv_snapshot,
    save_json_snapshot,
)


def make_snapshot() -> HistoricalDataSnapshot:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    bars = tuple(
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=100.0 + index,
            high=101.0 + index,
            low=99.0 + index,
            close=100.5 + index,
            volume=1_000.0 + index,
        )
        for index in range(3)
    )
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="AAPL",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=bars,
    )


def test_json_snapshot_round_trip_preserves_bars_and_provenance(tmp_path):
    snapshot = make_snapshot()
    path = save_json_snapshot(snapshot, tmp_path / "aapl.json")

    restored = load_json_snapshot(path)

    assert restored == snapshot
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["checksum_sha256"]
    assert document["metadata"]["source"] == "local-fixture"


def test_json_snapshot_rejects_altered_data(tmp_path):
    path = save_json_snapshot(make_snapshot(), tmp_path / "aapl.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["bars"][0]["close"] = "999.0"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(HistoricalSnapshotError, match="checksum"):
        load_json_snapshot(path)


def test_csv_snapshot_round_trip_preserves_bars_and_provenance(tmp_path):
    snapshot = make_snapshot()
    data_path, metadata_path = save_csv_snapshot(
        snapshot,
        tmp_path / "aapl.csv",
    )

    restored = load_csv_snapshot(data_path)

    assert restored == snapshot
    assert metadata_path.name == "aapl.csv.metadata.json"
    assert load_csv_snapshot(data_path).metadata.ticker == "AAPL"


def test_csv_snapshot_rejects_altered_data(tmp_path):
    data_path, _ = save_csv_snapshot(
        make_snapshot(),
        tmp_path / "aapl.csv",
    )
    rows = data_path.read_text(encoding="utf-8").splitlines()
    rows[1] = rows[1].replace("1000.0", "999.0")
    data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with pytest.raises(HistoricalSnapshotError, match="checksum"):
        load_csv_snapshot(data_path)


def test_snapshot_requires_strictly_increasing_timestamps():
    snapshot = make_snapshot()
    duplicate = snapshot.bars[0]

    with pytest.raises(ValueError, match="strictly increasing"):
        HistoricalDataSnapshot(
            metadata=snapshot.metadata,
            bars=(snapshot.bars[0], duplicate),
        )
