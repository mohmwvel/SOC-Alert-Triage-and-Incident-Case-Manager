"""Resumable downloads, checksum checks, and safe archive extraction."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.discover import LOCAL_DATASET_ID
from dataset_manager.errors import DatasetManagerError
from dataset_manager.registry import source_by_id
from dataset_manager.storage import assert_inside_store, ensure_store_dirs, file_sha256

ZIP_MAGIC = b"PK\x03\x04"
MAX_UNCOMPRESSED_BYTES = 2_000_000_000


def download_with_resume(url: str, destination: Path, timeout: int = 60) -> Path:
    """Download ``url`` into ``destination``, resuming a ``.partial`` file when the server allows it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    existing = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "soc-dataset-manager"})
    if existing > 0:
        request.add_header("Range", f"bytes={existing}-")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            code = getattr(response, "status", None) or response.getcode()
            if code == 206 and existing > 0:
                mode = "ab"
            elif code == 200:
                mode = "wb"
            else:
                raise DatasetManagerError(f"Unexpected HTTP status {code} for {url}")
            with partial.open(mode) as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
    except DatasetManagerError:
        raise
    except Exception as err:
        raise DatasetManagerError(f"Download failed for {url}: {err}") from err
    partial.replace(destination)
    return destination


def verify_sha256(path: Path, expected: str | None) -> str:
    digest = file_sha256(path)
    if expected and digest.lower() != expected.lower():
        path.unlink(missing_ok=True)
        raise DatasetManagerError(
            f"Checksum mismatch for {path.name}: expected {expected}, got {digest}"
        )
    return digest


def assert_zip_magic(path: Path) -> None:
    with path.open("rb") as stream:
        signature = stream.read(4)
    if signature != ZIP_MAGIC:
        path.unlink(missing_ok=True)
        raise DatasetManagerError(f"{path.name} is not a ZIP archive")


def safe_extract_zip(zip_path: Path, dest_dir: Path, store_dir: Path) -> list[Path]:
    """Extract CSV members into ``dest_dir`` and reject paths that leave the store."""
    dest = assert_inside_store(dest_dir, store_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total = 0
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            file_name = Path(member.filename).name
            if not file_name or file_name.startswith("."):
                continue
            if Path(file_name).suffix.lower() != ".csv":
                continue
            total += member.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                raise DatasetManagerError("Archive expands beyond the size limit")
            target = assert_inside_store(dest / file_name, store_dir)
            if dest.resolve() not in target.parents:
                raise DatasetManagerError(f"Unsafe archive member: {member.filename}")
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted.append(target)
    if not extracted:
        raise DatasetManagerError("No CSV files were found in the archive")
    return sorted(extracted)


def download_source(
    store_dir: Path,
    source_id: str,
    *,
    url: str | None = None,
    expected_sha256: str | None = None,
    timeout: int = 60,
) -> dict:
    """Download an allowlisted source into the store.

    CIC-IDS2017 is not downloaded again when ``cic-ids2017-local`` already has files.
    Other sources are refused until the registry carries a checksum.
    """
    initialize_store(store_dir)
    spec = source_by_id(source_id)
    store = ensure_store_dirs(store_dir)
    if source_id == "cic-ids2017":
        connection = connect(store_dir)
        try:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM dataset_files WHERE dataset_id = ?",
                (LOCAL_DATASET_ID,),
            ).fetchone()
            if row and row["n"]:
                add_event(connection, "download_skipped", "Using the local CIC-IDS2017 copy")
                connection.commit()
                return {"status": "skipped_local", "dataset_id": LOCAL_DATASET_ID}
        finally:
            connection.close()

    checksum = expected_sha256 if expected_sha256 is not None else spec.checksum_sha256
    if source_id != "cic-ids2017" and not checksum:
        raise DatasetManagerError(
            f"{source_id} has no published checksum in the registry, so it was not downloaded"
        )
    download_url = url or spec.download_url
    if not download_url:
        raise DatasetManagerError(f"{source_id} has no official download URL in the registry")

    archive_path = store / "downloads" / f"{source_id}.zip"
    download_with_resume(download_url, archive_path, timeout=timeout)
    assert_zip_magic(archive_path)
    digest = verify_sha256(archive_path, checksum)
    extracted = safe_extract_zip(archive_path, store / "extracted" / source_id, store)
    dataset_id = f"{source_id}-downloaded"
    connection = connect(store_dir)
    try:
        connection.execute(
            """
            INSERT INTO datasets (
                dataset_id, source_id, version, origin, status, byte_size,
                sha256, license_decision, store_path, created_at
            ) VALUES (?, ?, 'official', 'remote', 'downloaded', ?, ?, NULL, ?, ?)
            ON CONFLICT(dataset_id) DO UPDATE SET
                status = 'downloaded',
                byte_size = excluded.byte_size,
                sha256 = excluded.sha256,
                store_path = excluded.store_path
            """,
            (dataset_id, source_id, archive_path.stat().st_size, digest, str(archive_path), utc_now()),
        )
        from dataset_manager.splits import role_for_filename, write_split_policy

        for path in extracted:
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
                (
                    dataset_id,
                    path.name,
                    str(path),
                    path.stat().st_size,
                    file_sha256(path),
                    role_for_filename(path.name, spec),
                ),
            )
        write_split_policy(connection, dataset_id, spec)
        checksum_note = "verified" if checksum else "not_published"
        add_event(connection, "download", f"{dataset_id} checksum {checksum_note} {digest}")
        connection.commit()
    finally:
        connection.close()
    return {
        "status": "downloaded",
        "dataset_id": dataset_id,
        "sha256": digest,
        "checksum": "verified" if checksum else "not_published",
        "files": [path.name for path in extracted],
    }
