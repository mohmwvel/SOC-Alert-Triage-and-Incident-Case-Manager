"""SQLite catalog for datasets, experiments, metrics, and approvals."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from dataset_manager.registry import SourceSpec, approved_sources
from dataset_manager.storage import ensure_store_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    publisher TEXT NOT NULL,
    official_page TEXT NOT NULL,
    schema_family TEXT NOT NULL,
    license_name TEXT NOT NULL,
    allowed_use TEXT NOT NULL,
    download_url TEXT,
    checksum_sha256 TEXT,
    label_column TEXT NOT NULL,
    excluded_columns_json TEXT NOT NULL,
    required_columns_json TEXT NOT NULL,
    split_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    version TEXT NOT NULL,
    origin TEXT NOT NULL,
    status TEXT NOT NULL,
    byte_size INTEGER,
    sha256 TEXT,
    license_decision TEXT,
    store_path TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES sources(source_id)
);
CREATE TABLE IF NOT EXISTS dataset_files (
    file_id INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    relative_name TEXT NOT NULL,
    absolute_path TEXT NOT NULL,
    byte_size INTEGER,
    sha256 TEXT,
    row_count INTEGER,
    role TEXT NOT NULL,
    UNIQUE(dataset_id, relative_name),
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS validations (
    validation_id INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    check_name TEXT NOT NULL,
    result TEXT NOT NULL,
    details TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS feature_maps (
    map_id INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    source_column TEXT NOT NULL,
    canonical_column TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT,
    UNIQUE(dataset_id, source_column),
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS split_policies (
    policy_id INTEGER PRIMARY KEY,
    dataset_id TEXT NOT NULL UNIQUE,
    train_files_json TEXT NOT NULL,
    validation_files_json TEXT NOT NULL,
    test_files_json TEXT NOT NULL,
    protected_test_excluded INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    status TEXT NOT NULL,
    artifact_dir TEXT NOT NULL,
    selected_by TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS experiment_metrics (
    metric_id INTEGER PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    candidate TEXT NOT NULL,
    split_name TEXT NOT NULL,
    precision REAL,
    recall REAL,
    f1 REAL,
    false_positive_rate REAL,
    true_positives INTEGER,
    false_positives INTEGER,
    false_negatives INTEGER,
    true_negatives INTEGER,
    confusion_matrix_json TEXT,
    used_for_selection INTEGER NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
CREATE TABLE IF NOT EXISTS model_versions (
    version_id INTEGER PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    feature_map_dataset_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
CREATE TABLE IF NOT EXISTS active_baseline (
    baseline_id INTEGER PRIMARY KEY CHECK (baseline_id = 1),
    model_path TEXT,
    feature_path TEXT,
    byte_size INTEGER,
    sha256 TEXT,
    snapshot_path TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS promotion_requests (
    request_id INTEGER PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    decided_at TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    action TEXT NOT NULL,
    details TEXT
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def database_path(store_dir: Path) -> Path:
    return Path(store_dir) / "catalog.sqlite"


def connect(store_dir: Path) -> sqlite3.Connection:
    store = ensure_store_dirs(store_dir)
    connection = sqlite3.connect(database_path(store), timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def add_event(connection: sqlite3.Connection, action: str, details: str) -> None:
    connection.execute(
        "INSERT INTO events (created_at, action, details) VALUES (?, ?, ?)",
        (utc_now(), action, details),
    )


def _split_payload(spec: SourceSpec) -> str:
    return json.dumps({
        "train": list(spec.train_files),
        "validation": list(spec.validation_files),
        "test": list(spec.test_files),
        "protected_test": list(spec.protected_test_files),
    })


def seed_sources(connection: sqlite3.Connection) -> None:
    for spec in approved_sources():
        connection.execute(
            """
            INSERT INTO sources (
                source_id, publisher, official_page, schema_family, license_name,
                allowed_use, download_url, checksum_sha256, label_column,
                excluded_columns_json, required_columns_json, split_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                publisher = excluded.publisher,
                official_page = excluded.official_page,
                schema_family = excluded.schema_family,
                license_name = excluded.license_name,
                allowed_use = excluded.allowed_use,
                download_url = excluded.download_url,
                checksum_sha256 = excluded.checksum_sha256,
                label_column = excluded.label_column,
                excluded_columns_json = excluded.excluded_columns_json,
                required_columns_json = excluded.required_columns_json,
                split_json = excluded.split_json
            """,
            (
                spec.source_id,
                spec.publisher,
                spec.official_page,
                spec.schema_family,
                spec.license_name,
                spec.allowed_use,
                spec.download_url,
                spec.checksum_sha256,
                spec.label_column,
                json.dumps(list(spec.excluded_columns)),
                json.dumps(list(spec.required_columns)),
                _split_payload(spec),
                utc_now(),
            ),
        )


def initialize_store(store_dir: Path) -> Path:
    """Create the catalog and seed the official source allowlist."""
    connection = connect(store_dir)
    try:
        connection.executescript(SCHEMA)
        seed_sources(connection)
        connection.commit()
    finally:
        connection.close()
    return database_path(store_dir)


def rows(connection: sqlite3.Connection, query: str, parameters: tuple = ()) -> list[dict]:
    return [dict(row) for row in connection.execute(query, parameters).fetchall()]
