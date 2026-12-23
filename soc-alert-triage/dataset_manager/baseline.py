"""Record a one-time hash of the live detector without modifying it."""

from __future__ import annotations

import shutil
from pathlib import Path

from dataset_manager.catalog import add_event, connect, initialize_store, rows, utc_now
from dataset_manager.storage import app_dir, assert_inside_store, file_sha256

LIVE_MODELS = (
    ("best_feature_classifier.joblib", "best_feature_columns.json"),
    ("cic_feature_classifier.joblib", "cic_feature_columns.json"),
)


def live_model_paths(app_directory: Path | None = None) -> tuple[Path, Path] | None:
    root = (app_directory or app_dir()) / "testing-data" / "cic-ids2017"
    for model_name, feature_name in LIVE_MODELS:
        model_path = root / model_name
        feature_path = root / feature_name
        if model_path.exists() and feature_path.exists():
            return model_path, feature_path
    return None


def snapshot_baseline(store_dir: Path, app_directory: Path | None = None) -> dict:
    """Insert the baseline row once. Later calls return that row unchanged."""
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        existing = connection.execute(
            "SELECT * FROM active_baseline WHERE baseline_id = 1"
        ).fetchone()
        if existing is not None:
            return dict(existing)
        located = live_model_paths(app_directory)
        if located is None:
            return {"baseline_id": None, "status": "missing"}
        model_path, feature_path = located
        digest = file_sha256(model_path)
        snapshot_dir = assert_inside_store(
            Path(store_dir) / "baselines" / "immutable" / digest,
            store_dir,
        )
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_model = snapshot_dir / "model.joblib"
        snapshot_features = snapshot_dir / "features.json"
        shutil.copy2(model_path, snapshot_model)
        shutil.copy2(feature_path, snapshot_features)
        if file_sha256(model_path) != digest or file_sha256(snapshot_model) != digest:
            raise RuntimeError("Baseline copy does not match the live model hash")
        connection.execute(
            """
            INSERT INTO active_baseline (
                baseline_id, model_path, feature_path, byte_size, sha256,
                snapshot_path, created_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(model_path),
                str(feature_path),
                model_path.stat().st_size,
                digest,
                str(snapshot_model),
                utc_now(),
            ),
        )
        add_event(connection, "baseline", f"Recorded immutable baseline {digest}")
        connection.commit()
        saved = rows(connection, "SELECT * FROM active_baseline WHERE baseline_id = 1")[0]
        return saved
    finally:
        connection.close()
