from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any

from backtesting.models import OHLCVBar


SNAPSHOT_SCHEMA_VERSION = 1
CSV_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


class HistoricalSnapshotError(ValueError):
    """Raised when a historical-data snapshot is malformed or altered."""


@dataclass(frozen=True, slots=True)
class HistoricalDataMetadata:
    """Provenance needed to reproduce a historical backtest input."""

    ticker: str
    interval: str
    source: str
    captured_at: datetime
    prices_adjusted: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("ticker", self.ticker),
            ("interval", self.interval),
            ("source", self.source),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if not isinstance(self.captured_at, datetime):
            raise TypeError("captured_at must be a datetime.")

        if not isinstance(self.prices_adjusted, bool):
            raise TypeError("prices_adjusted must be a bool.")


@dataclass(frozen=True, slots=True)
class HistoricalDataSnapshot:
    """Immutable OHLCV data and its provenance for reproducible backtests."""

    metadata: HistoricalDataMetadata
    bars: tuple[OHLCVBar, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, HistoricalDataMetadata):
            raise TypeError("metadata must be HistoricalDataMetadata.")

        object.__setattr__(self, "bars", tuple(self.bars))

        if not self.bars:
            raise ValueError("A snapshot requires at least one OHLCV bar.")

        if not all(isinstance(bar, OHLCVBar) for bar in self.bars):
            raise TypeError("Snapshot bars must be OHLCVBar instances.")

        timestamps = [bar.timestamp for bar in self.bars]
        if any(
            current <= previous
            for previous, current in zip(timestamps, timestamps[1:])
        ):
            raise ValueError("Snapshot timestamps must be strictly increasing.")


def snapshot_checksum(snapshot: HistoricalDataSnapshot) -> str:
    """Return the stable checksum used to identify a snapshot's exact input."""
    return _checksum(_snapshot_payload(snapshot))


def save_json_snapshot(
    snapshot: HistoricalDataSnapshot,
    path: str | Path,
) -> Path:
    """Write a self-contained JSON snapshot with a data-integrity checksum."""
    payload = _snapshot_payload(snapshot)
    document = {
        **payload,
        "checksum_sha256": snapshot_checksum(snapshot),
    }
    destination = _write_text(path, _canonical_json(document) + "\n")
    return destination


def load_json_snapshot(path: str | Path) -> HistoricalDataSnapshot:
    """Load and verify a self-contained JSON snapshot."""
    document = _read_json(path)
    checksum = _required_checksum(document)
    payload = {
        key: value
        for key, value in document.items()
        if key != "checksum_sha256"
    }
    _verify_checksum(payload, checksum)
    return _snapshot_from_payload(payload)


def save_csv_snapshot(
    snapshot: HistoricalDataSnapshot,
    path: str | Path,
) -> tuple[Path, Path]:
    """Write OHLCV CSV data and a verified JSON provenance sidecar."""
    destination = Path(path)
    rows = StringIO(newline="")
    writer = csv.DictWriter(rows, fieldnames=CSV_COLUMNS)
    writer.writeheader()

    for bar in snapshot.bars:
        writer.writerow(_bar_to_dict(bar))

    data_path = _write_text(destination, rows.getvalue())
    payload = _snapshot_payload(snapshot)
    sidecar = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "format": "csv",
        "data_file": data_path.name,
        "metadata": payload["metadata"],
        "checksum_sha256": snapshot_checksum(snapshot),
    }
    sidecar_path = _write_text(
        _csv_metadata_path(data_path),
        _canonical_json(sidecar) + "\n",
    )
    return data_path, sidecar_path


def load_csv_snapshot(path: str | Path) -> HistoricalDataSnapshot:
    """Load CSV OHLCV data and verify it against its provenance sidecar."""
    data_path = Path(path)
    sidecar = _read_json(_csv_metadata_path(data_path))

    if sidecar.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise HistoricalSnapshotError("Unsupported snapshot schema version.")
    if sidecar.get("format") != "csv":
        raise HistoricalSnapshotError("Snapshot sidecar is not for CSV data.")
    if sidecar.get("data_file") != data_path.name:
        raise HistoricalSnapshotError("Snapshot sidecar references another data file.")

    checksum = _required_checksum(sidecar)
    metadata = sidecar.get("metadata")
    if not isinstance(metadata, dict):
        raise HistoricalSnapshotError("Snapshot metadata must be an object.")

    try:
        with data_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
                raise HistoricalSnapshotError("CSV columns do not match snapshot format.")
            bars = tuple(_bar_from_dict(row) for row in reader)
    except csv.Error as exc:
        raise HistoricalSnapshotError("CSV data is malformed.") from exc

    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "metadata": metadata,
        "bars": [_bar_to_dict(bar) for bar in bars],
    }
    _verify_checksum(payload, checksum)
    return _snapshot_from_payload(payload)


def _snapshot_payload(snapshot: HistoricalDataSnapshot) -> dict[str, Any]:
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "metadata": {
            "ticker": snapshot.metadata.ticker,
            "interval": snapshot.metadata.interval,
            "source": snapshot.metadata.source,
            "captured_at": snapshot.metadata.captured_at.isoformat(),
            "prices_adjusted": snapshot.metadata.prices_adjusted,
        },
        "bars": [_bar_to_dict(bar) for bar in snapshot.bars],
    }


def _snapshot_from_payload(payload: dict[str, Any]) -> HistoricalDataSnapshot:
    if payload.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise HistoricalSnapshotError("Unsupported snapshot schema version.")

    metadata = payload.get("metadata")
    bars = payload.get("bars")
    if not isinstance(metadata, dict) or not isinstance(bars, list):
        raise HistoricalSnapshotError("Snapshot must contain metadata and bars.")

    try:
        return HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker=metadata["ticker"],
                interval=metadata["interval"],
                source=metadata["source"],
                captured_at=datetime.fromisoformat(metadata["captured_at"]),
                prices_adjusted=metadata["prices_adjusted"],
            ),
            bars=tuple(_bar_from_dict(bar) for bar in bars),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HistoricalSnapshotError("Snapshot content is invalid.") from exc


def _bar_to_dict(bar: OHLCVBar) -> dict[str, str]:
    return {
        "timestamp": bar.timestamp.isoformat(),
        "open": repr(float(bar.open)),
        "high": repr(float(bar.high)),
        "low": repr(float(bar.low)),
        "close": repr(float(bar.close)),
        "volume": repr(float(bar.volume)),
    }


def _bar_from_dict(data: dict[str, Any]) -> OHLCVBar:
    if set(data) != set(CSV_COLUMNS):
        raise HistoricalSnapshotError("OHLCV row does not match snapshot format.")

    try:
        return OHLCVBar(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            open=float(data["open"]),
            high=float(data["high"]),
            low=float(data["low"]),
            close=float(data["close"]),
            volume=float(data["volume"]),
        )
    except (TypeError, ValueError) as exc:
        raise HistoricalSnapshotError("OHLCV row is invalid.") from exc


def _checksum(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _verify_checksum(payload: dict[str, Any], checksum: str) -> None:
    if _checksum(payload) != checksum:
        raise HistoricalSnapshotError("Snapshot checksum does not match data.")


def _required_checksum(document: dict[str, Any]) -> str:
    checksum = document.get("checksum_sha256")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise HistoricalSnapshotError("Snapshot checksum is missing or invalid.")
    return checksum


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            document = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HistoricalSnapshotError("Snapshot JSON cannot be read.") from exc

    if not isinstance(document, dict):
        raise HistoricalSnapshotError("Snapshot JSON must be an object.")
    return document


def _csv_metadata_path(data_path: Path) -> Path:
    return data_path.with_suffix(f"{data_path.suffix}.metadata.json")


def _write_text(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, destination)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise

    return destination
