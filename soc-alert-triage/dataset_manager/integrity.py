"""Verify registered dataset files and their archive manifests before evaluation."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import zipfile
from pathlib import Path, PurePosixPath
from typing import Mapping

from dataset_manager.download import _csv_member_path
from dataset_manager.errors import DatasetManagerError
from dataset_manager.storage import assert_store_allowed, file_sha256

_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")


def verify_file_hash_manifest(
    files: Mapping[str, Path],
    expected_hashes: Mapping[str, str],
    *,
    context: str,
) -> dict[str, str]:
    """Hash each named file before use and fail closed on missing or changed files."""
    verified: dict[str, str] = {}
    for name, file_path in sorted(files.items()):
        expected = expected_hashes.get(name)
        if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
            raise DatasetManagerError(
                f"{context} has no valid registered SHA-256 for {name}"
            )
        path = Path(file_path)
        if not path.is_file():
            raise DatasetManagerError(f"{context} file is missing: {name} ({path})")
        try:
            actual = file_sha256(path)
        except OSError as err:
            raise DatasetManagerError(f"Cannot hash {context} file {name}: {err}") from err
        if actual.lower() != expected.lower():
            raise DatasetManagerError(
                f"{context} SHA-256 mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )
        verified[name] = actual
    return verified


def verify_json_hash_manifest(
    files: Mapping[str, Path],
    manifest_path: Path,
    *,
    context: str,
) -> dict[str, str]:
    """Verify named files against the source_hashes mapping in a JSON manifest."""
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise DatasetManagerError(
            f"Cannot read {context} hash manifest {manifest_path}: {err}"
        ) from err
    if not isinstance(manifest, dict):
        raise DatasetManagerError(f"{context} hash manifest must be a JSON object")
    source_hashes = manifest.get("source_hashes")
    if not isinstance(source_hashes, dict) or any(
        not isinstance(name, str) or not isinstance(digest, str)
        for name, digest in source_hashes.items()
    ):
        raise DatasetManagerError(
            f"{context} hash manifest has no valid source_hashes mapping"
        )
    return verify_file_hash_manifest(
        files,
        source_hashes,
        context=context,
    )


def _read_registered_dataset(store: Path, dataset_id: str) -> tuple[dict, list[dict]]:
    catalog_path = store / "catalog.sqlite"
    if not catalog_path.is_file():
        raise DatasetManagerError(f"Dataset catalog is missing: {catalog_path}")
    connection = sqlite3.connect(f"{catalog_path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if dataset is None:
            raise DatasetManagerError(f"Unknown dataset: {dataset_id}")
        files = connection.execute(
            """
            SELECT relative_name, absolute_path, byte_size, sha256, role
            FROM dataset_files WHERE dataset_id = ? ORDER BY relative_name
            """,
            (dataset_id,),
        ).fetchall()
        return dict(dataset), [dict(row) for row in files]
    finally:
        connection.close()


def _normalized_relative_name(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if (
        relative.is_absolute()
        or any(part in {"", ".", ".."} or ":" in part for part in relative.parts)
        or relative.as_posix() != normalized
    ):
        raise DatasetManagerError(f"Unsafe registered dataset path: {name}")
    return relative


def _hash_archive_csv_members(
    archive_path: Path,
    *,
    preserve_paths: bool,
) -> dict[str, dict[str, int | str]]:
    members: dict[str, dict[str, int | str]] = {}
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                relative = _csv_member_path(member.filename, preserve_paths)
                if relative is None:
                    continue
                name = relative.as_posix()
                if name in members:
                    raise DatasetManagerError(
                        f"Duplicate CSV member in registered archive: {name}"
                    )
                digest = hashlib.sha256()
                with archive.open(member) as source:
                    while block := source.read(1024 * 1024):
                        digest.update(block)
                members[name] = {
                    "byte_size": int(member.file_size),
                    "sha256": digest.hexdigest(),
                }
    except (OSError, EOFError, RuntimeError, zipfile.BadZipFile) as err:
        raise DatasetManagerError(
            f"Cannot verify CSV members in archive {archive_path}: {err}"
        ) from err
    return members


def _verify_archive_manifest(
    store: Path,
    dataset: dict,
    files: list[dict],
) -> tuple[Path, dict[str, dict]]:
    dataset_id = str(dataset["dataset_id"])
    source_id = str(dataset["source_id"])
    extraction_name = (
        dataset_id
        if dataset["origin"] == "user_supplied_external"
        else source_id
    )
    extraction_root = (store / "extracted" / extraction_name).resolve()
    try:
        extraction_root.relative_to(store.resolve())
    except ValueError as err:
        raise DatasetManagerError("Dataset extraction directory escapes the store") from err
    if not extraction_root.is_dir():
        raise DatasetManagerError(f"Dataset extraction directory is missing: {extraction_root}")

    manifest_path = extraction_root / "_dataset_manifest.json"
    manifest_files: dict[str, dict] = {}
    if manifest_path.exists():
        try:
            manifest_path.resolve().relative_to(extraction_root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as err:
            raise DatasetManagerError(
                f"Cannot read dataset archive manifest {manifest_path}: {err}"
            ) from err
        if not isinstance(manifest, dict):
            raise DatasetManagerError("Dataset archive manifest must be a JSON object")
        if (
            manifest.get("dataset_id") != dataset_id
            or manifest.get("source_id") != source_id
            or manifest.get("archive_sha256") != dataset["sha256"]
        ):
            raise DatasetManagerError(
                "Dataset archive manifest does not match the registered archive metadata"
            )
        entries = manifest.get("files")
        if not isinstance(entries, list):
            raise DatasetManagerError("Dataset archive manifest has no file list")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("relative_name"), str):
                raise DatasetManagerError("Dataset archive manifest contains an invalid file entry")
            name = entry["relative_name"]
            _normalized_relative_name(name)
            if name in manifest_files:
                raise DatasetManagerError(f"Duplicate file in dataset archive manifest: {name}")
            manifest_files[name] = entry
    elif dataset["origin"] == "user_supplied_external":
        raise DatasetManagerError(f"Dataset archive manifest is missing: {manifest_path}")

    registered_files = {row["relative_name"]: row for row in files}
    if len(registered_files) != len(files):
        raise DatasetManagerError("Dataset catalog contains duplicate registered file names")
    if manifest_files and set(manifest_files) != set(registered_files):
        raise DatasetManagerError(
            "Dataset archive manifest file list does not match registered CSV files"
        )
    for name, row in registered_files.items():
        _normalized_relative_name(name)
        entry = manifest_files.get(name)
        if entry is not None and (
            entry.get("sha256") != row["sha256"]
            or entry.get("byte_size") != row["byte_size"]
            or entry.get("role") != row["role"]
        ):
            raise DatasetManagerError(
                f"Archive manifest metadata does not match the catalog for {name}"
            )

    csv_names_on_disk = {
        path.relative_to(extraction_root).as_posix()
        for path in extraction_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".csv"
    }
    missing_csvs = sorted(set(registered_files) - csv_names_on_disk)
    if missing_csvs:
        raise DatasetManagerError(
            f"Registered extracted CSVs are missing: {missing_csvs}"
        )
    extra_csvs = sorted(csv_names_on_disk - set(registered_files))
    if extra_csvs:
        raise DatasetManagerError(
            f"Unregistered CSVs are present in the extraction: {extra_csvs}"
        )

    for name, row in registered_files.items():
        relative = _normalized_relative_name(name)
        expected_path = extraction_root.joinpath(*relative.parts)
        try:
            expected_resolved = expected_path.resolve()
            expected_resolved.relative_to(extraction_root)
        except ValueError as err:
            raise DatasetManagerError(
                f"Extracted dataset file escapes its directory: {name}"
            ) from err
        registered_path = Path(row["absolute_path"]).resolve()
        if registered_path != expected_resolved:
            raise DatasetManagerError(
                f"Registered dataset file was replaced or relocated: {name}"
            )

    return extraction_root, manifest_files


def verify_registered_dataset_integrity(
    store_dir: Path,
    dataset_id: str,
) -> dict:
    """Verify all registered CSVs and, when present, their source archive/manifest."""
    store = assert_store_allowed(store_dir)
    dataset, files = _read_registered_dataset(store, dataset_id)
    if not files:
        raise DatasetManagerError(f"Dataset {dataset_id} has no registered CSV files")

    archive_path_value = str(dataset.get("store_path") or "")
    archive_sha256: str | None = None
    archive_members: dict[str, dict[str, int | str]] | None = None
    if archive_path_value:
        archive_path = Path(archive_path_value).resolve()
        try:
            archive_path.relative_to(store)
        except ValueError as err:
            raise DatasetManagerError("Registered dataset archive escapes the store") from err
        expected_archive_sha256 = dataset.get("sha256")
        if not isinstance(expected_archive_sha256, str) or not _SHA256_RE.fullmatch(
            expected_archive_sha256
        ):
            raise DatasetManagerError("Registered dataset archive has no valid SHA-256")
        if not archive_path.is_file():
            raise DatasetManagerError(f"Registered dataset archive is missing: {archive_path}")
        try:
            archive_sha256 = file_sha256(archive_path)
        except OSError as err:
            raise DatasetManagerError(
                f"Cannot hash registered dataset archive {archive_path}: {err}"
            ) from err
        if archive_sha256.lower() != expected_archive_sha256.lower():
            raise DatasetManagerError(
                "Registered dataset archive SHA-256 mismatch: "
                f"expected {expected_archive_sha256}, got {archive_sha256}"
            )
        if dataset["origin"] == "user_supplied_external":
            expected_id = f"{dataset['source_id']}-{expected_archive_sha256[:16]}"
            if dataset_id != expected_id:
                raise DatasetManagerError("Dataset ID does not match its registered archive hash")
        _, manifest_files = _verify_archive_manifest(store, dataset, files)
        archive_members = _hash_archive_csv_members(
            archive_path,
            preserve_paths=dataset["origin"] == "user_supplied_external",
        )
        registered_names = {row["relative_name"] for row in files}
        if set(archive_members) != registered_names:
            raise DatasetManagerError(
                "CSV members in the source archive do not match registered extracted files"
            )
        registered_by_name = {row["relative_name"]: row for row in files}
        for name, member in archive_members.items():
            registered = registered_by_name[name]
            if (
                member["sha256"] != registered["sha256"]
                or member["byte_size"] != registered["byte_size"]
            ):
                raise DatasetManagerError(
                    f"Source archive CSV does not match its extracted-file manifest: {name}"
                )
            if manifest_files and (
                member["sha256"] != manifest_files[name].get("sha256")
                or member["byte_size"] != manifest_files[name].get("byte_size")
            ):
                raise DatasetManagerError(
                    f"Source archive CSV does not match archive manifest: {name}"
                )

    file_paths = {
        row["relative_name"]: Path(row["absolute_path"])
        for row in files
    }
    expected_hashes = {
        row["relative_name"]: row["sha256"]
        for row in files
    }
    verified_files = verify_file_hash_manifest(
        file_paths,
        expected_hashes,
        context=f"Dataset {dataset_id}",
    )
    return {
        "dataset_id": dataset_id,
        "archive_sha256": archive_sha256,
        "files": verified_files,
    }
