"""Find approved datasets, preferring CIC-IDS2017 copies already on disk."""

from __future__ import annotations

import json
from pathlib import Path

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.registry import SourceSpec, source_by_id
from dataset_manager.storage import app_dir, file_sha256

LOCAL_DATASET_ID = "cic-ids2017-local"


def default_cic_search_dirs() -> list[Path]:
    application = app_dir()
    return [
        application / "testing-data" / "cic-ids2017" / "original",
        application.parent / "MachineLearningCVE",
    ]


def _preferred_copy(paths: list[Path]) -> Path:
    for path in paths:
        if "original" in {part.lower() for part in path.parts}:
            return path
    return sorted(paths, key=lambda item: str(item).lower())[0]


def _role_for(file_name: str, spec: SourceSpec) -> str:
    if file_name in spec.train_files:
        return "train"
    if file_name in spec.validation_files:
        return "validation"
    if file_name in spec.test_files or file_name in spec.protected_test_files:
        return "test"
    lowered = file_name.lower()
    if spec.source_id == "cic-ids2017" and ("thursday" in lowered or "friday" in lowered):
        return "test"
    return "unassigned"


def _upsert_dataset(connection, dataset_id: str, spec: SourceSpec, origin: str, status: str, store_path: str) -> None:
    existing = connection.execute(
        "SELECT dataset_id FROM datasets WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()
    if existing is None:
        connection.execute(
            """
            INSERT INTO datasets (
                dataset_id, source_id, version, origin, status, byte_size,
                sha256, license_decision, store_path, created_at
            ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
            """,
            (dataset_id, spec.source_id, "official", origin, status, store_path, utc_now()),
        )
    else:
        connection.execute(
            "UPDATE datasets SET origin = ?, status = ?, store_path = ? WHERE dataset_id = ?",
            (origin, status, store_path, dataset_id),
        )


def ensure_remote_placeholders(connection) -> None:
    from dataset_manager.registry import approved_sources

    for spec in approved_sources():
        if spec.source_id == "cic-ids2017":
            continue
        _upsert_dataset(
            connection,
            spec.source_id,
            spec,
            origin="remote",
            status="registered_not_fetched",
            store_path="",
        )


def discover_local_cic(store_dir: Path, search_dirs: list[Path] | None = None) -> dict:
    """Register local CIC-IDS2017 CSVs. The canonical copy is ``original/``."""
    initialize_store(store_dir)
    directories = search_dirs if search_dirs is not None else default_cic_search_dirs()
    spec = source_by_id("cic-ids2017")
    grouped: dict[str, list[Path]] = {}
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.csv")):
            grouped.setdefault(path.name, []).append(path)

    connection = connect(store_dir)
    try:
        ensure_remote_placeholders(connection)
        if not grouped:
            add_event(connection, "discover", "No local CIC-IDS2017 CSV files were found")
            connection.commit()
            return {"dataset_id": LOCAL_DATASET_ID, "files": [], "status": "not_found"}

        _upsert_dataset(
            connection,
            LOCAL_DATASET_ID,
            spec,
            origin="local",
            status="discovered",
            store_path="",
        )
        kept: list[dict] = []
        total_bytes = 0
        for name, paths in sorted(grouped.items()):
            chosen = _preferred_copy(paths)
            digest = file_sha256(chosen)
            size = chosen.stat().st_size
            total_bytes += size
            role = _role_for(name, spec)
            connection.execute(
                """
                INSERT INTO dataset_files (
                    dataset_id, relative_name, absolute_path, byte_size, sha256, row_count, role
                ) VALUES (?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(dataset_id, relative_name) DO UPDATE SET
                    absolute_path = excluded.absolute_path,
                    byte_size = excluded.byte_size,
                    sha256 = excluded.sha256,
                    role = excluded.role
                """,
                (LOCAL_DATASET_ID, name, str(chosen.resolve()), size, digest, role),
            )
            skipped = [str(path) for path in paths if path != chosen]
            if skipped:
                add_event(
                    connection,
                    "discover_duplicate_location",
                    json.dumps({"kept": str(chosen), "skipped": skipped}),
                )
            kept.append({"name": name, "path": str(chosen), "role": role, "sha256": digest, "bytes": size})

        connection.execute(
            "UPDATE datasets SET byte_size = ?, status = ? WHERE dataset_id = ?",
            (total_bytes, "discovered", LOCAL_DATASET_ID),
        )
        from dataset_manager.splits import write_split_policy

        write_split_policy(connection, LOCAL_DATASET_ID, spec)
        add_event(connection, "discover", f"Registered {len(kept)} local CIC-IDS2017 files")
        connection.commit()
        return {"dataset_id": LOCAL_DATASET_ID, "files": kept, "status": "discovered"}
    finally:
        connection.close()
