"""Explicit feature decisions. Unknown columns stay in quarantine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dataset_manager.catalog import add_event, connect, initialize_store
from dataset_manager.errors import DatasetManagerError
from dataset_manager.registry import SourceSpec, source_by_id

LABEL_NAMES = {"label"}
TIMESTAMP_NAMES = {"timestamp"}
IP_NAMES = {
    "source ip",
    "destination ip",
    "src ip",
    "dst ip",
    "sourceip",
    "destinationip",
}


def normalise_name(name: str) -> str:
    return " ".join(str(name).strip().split()).casefold()


def classify_column(name: str, sample: pd.Series | None) -> tuple[str, str]:
    """Return ``(decision, reason)`` for one source column."""
    normalised = normalise_name(name)
    compact = normalised.replace(" ", "")
    if normalised in LABEL_NAMES or compact == "label":
        return "exclude_label", "Label is ground truth and is excluded from features"
    if normalised in TIMESTAMP_NAMES or compact == "timestamp":
        return "exclude_timestamp", "Timestamp is excluded from features"
    if normalised in IP_NAMES or compact in {"sourceip", "destinationip"}:
        return "exclude_identity", "IP identity is excluded from features"
    if sample is not None:
        numeric = pd.to_numeric(sample, errors="coerce")
        if int(numeric.notna().sum()) > 0:
            return "use", "Numeric flow field"
    return "quarantine", "Column is not a known numeric feature and was not dropped silently"


def map_dataset_features(store_dir: Path, dataset_id: str, sample_rows: int = 50) -> dict:
    """Build a feature map from registered files. Quarantine blocks training."""
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if dataset is None:
            raise DatasetManagerError(f"Unknown dataset: {dataset_id}")
        spec = source_by_id(dataset["source_id"])
        files = connection.execute(
            "SELECT absolute_path FROM dataset_files WHERE dataset_id = ? ORDER BY relative_name",
            (dataset_id,),
        ).fetchall()
        if not files:
            raise DatasetManagerError(f"{dataset_id} has no files to map")
        frames = []
        for file_row in files:
            frames.append(pd.read_csv(
                file_row["absolute_path"],
                dtype=str,
                nrows=sample_rows,
                low_memory=False,
            ))
        sample = pd.concat(frames, ignore_index=True)
        sample.columns = [str(column).strip() for column in sample.columns]
        connection.execute("DELETE FROM feature_maps WHERE dataset_id = ?", (dataset_id,))
        decisions = []
        for column in sample.columns:
            decision, reason = classify_column(column, sample[column])
            _reject_forbidden_use(column, decision, spec)
            connection.execute(
                """
                INSERT INTO feature_maps (
                    dataset_id, source_column, canonical_column, decision, reason
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (dataset_id, column, normalise_name(column), decision, reason),
            )
            decisions.append({"column": column, "decision": decision, "reason": reason})
        quarantined = [item["column"] for item in decisions if item["decision"] == "quarantine"]
        status = "quarantined" if quarantined else "mapped"
        connection.execute(
            "UPDATE datasets SET status = ? WHERE dataset_id = ?",
            (status, dataset_id),
        )
        add_event(
            connection,
            "feature_map",
            f"{dataset_id} {status}; quarantined={len(quarantined)}",
        )
        connection.commit()
        return {"dataset_id": dataset_id, "status": status, "columns": decisions}
    finally:
        connection.close()


def _reject_forbidden_use(column: str, decision: str, spec: SourceSpec) -> None:
    if decision != "use":
        return
    normalised = normalise_name(column)
    forbidden = {normalise_name(name) for name in spec.excluded_columns}
    if normalised in forbidden or normalised in LABEL_NAMES | TIMESTAMP_NAMES | IP_NAMES:
        raise DatasetManagerError(f"Refusing to use protected column {column} as a feature")


def usable_columns(store_dir: Path, dataset_id: str) -> list[str]:
    connection = connect(store_dir)
    try:
        found = connection.execute(
            """
            SELECT source_column, decision FROM feature_maps
            WHERE dataset_id = ? ORDER BY map_id
            """,
            (dataset_id,),
        ).fetchall()
    finally:
        connection.close()
    if not found:
        raise DatasetManagerError(f"{dataset_id} has no feature map")
    quarantined = [row["source_column"] for row in found if row["decision"] == "quarantine"]
    if quarantined:
        raise DatasetManagerError(
            "Training is blocked until quarantined columns are classified: "
            + ", ".join(quarantined)
        )
    columns = [row["source_column"] for row in found if row["decision"] == "use"]
    if not columns:
        raise DatasetManagerError(f"{dataset_id} has no usable features")
    return columns
