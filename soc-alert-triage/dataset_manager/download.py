"""Resumable downloads, checksum checks, and safe archive extraction."""

from __future__ import annotations

import hashlib
import json
import shutil
import unicodedata
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.discover import LOCAL_DATASET_ID
from dataset_manager.errors import DatasetManagerError
from dataset_manager.registry import source_by_id
from dataset_manager.storage import assert_inside_store, ensure_store_dirs, file_sha256

ZIP_MAGIC = b"PK\x03\x04"
MAX_UNCOMPRESSED_BYTES = 2_000_000_000
MAX_CIC_DDOS2019_UNCOMPRESSED_BYTES = 30_000_000_000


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


def _csv_member_path(member_name: str, preserve_paths: bool) -> PurePosixPath | None:
    normalized = member_name.replace("\\", "/")
    member_path = PurePosixPath(normalized)
    if (
        member_path.is_absolute()
        or any(part in {"", ".", ".."} or ":" in part for part in member_path.parts)
    ):
        raise DatasetManagerError(f"Unsafe archive member: {member_name}")
    if member_path.suffix.lower() != ".csv":
        return None
    if any(part.startswith(".") for part in member_path.parts):
        return None
    return member_path if preserve_paths else PurePosixPath(member_path.name)


def _archive_path_key(relative_path: PurePosixPath) -> str:
    return unicodedata.normalize("NFC", relative_path.as_posix()).casefold()


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    store_dir: Path,
    *,
    preserve_paths: bool = False,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    file_hashes: dict[str, str] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[Path]:
    """Extract CSV members safely, optionally retaining archive paths and recording hashes."""
    dest = assert_inside_store(dest_dir, store_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total = 0
    processed = 0
    seen_paths: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = _csv_member_path(member.filename, preserve_paths)
            if relative is None:
                continue
            total += member.file_size
            if total > max_uncompressed_bytes:
                raise DatasetManagerError("Archive expands beyond the size limit")
            relative_name = relative.as_posix()
            path_key = _archive_path_key(relative)
            previous_name = seen_paths.get(path_key)
            if previous_name is not None:
                raise DatasetManagerError(
                    "Duplicate CSV archive member paths after filesystem "
                    f"normalization: {previous_name!r} and {relative_name!r}"
                )
            seen_paths[path_key] = relative_name
            target = assert_inside_store(dest.joinpath(*relative.parts), store_dir)
            if dest.resolve() not in target.parents:
                raise DatasetManagerError(f"Unsafe archive member: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.open(member) as source, target.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    processed += len(block)
                    if progress and (processed % (256 * 1024 * 1024) < len(block)):
                        progress(relative_name, processed, total)
            if file_hashes is not None:
                file_hashes[relative_name] = digest.hexdigest()
            extracted.append(target)
    if file_hashes is not None and extracted and progress:
        progress(extracted[-1].relative_to(dest).as_posix(), processed, total)
    if not extracted:
        raise DatasetManagerError("No CSV files were found in the archive")
    return sorted(extracted)


def _copy_with_sha256(source_path: Path, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    byte_count = 0
    with source_path.open("rb") as source, destination.open("wb") as output:
        while block := source.read(1024 * 1024):
            output.write(block)
            digest.update(block)
            byte_count += len(block)
    return digest.hexdigest(), byte_count


def import_local_archive(
    store_dir: Path,
    source_id: str,
    archive_path: Path,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Copy, hash, safely extract, and register a user-supplied official archive."""
    if source_id != "cic-ddos2019":
        raise DatasetManagerError("Local archive import is currently supported only for cic-ddos2019")

    source_archive = Path(archive_path).expanduser().resolve()
    if not source_archive.is_file():
        raise DatasetManagerError(f"Archive file does not exist: {source_archive}")
    with source_archive.open("rb") as archive_stream:
        if archive_stream.read(4) != ZIP_MAGIC:
            raise DatasetManagerError(f"{source_archive.name} is not a ZIP archive")

    with zipfile.ZipFile(source_archive) as archive:
        csv_members = []
        total_uncompressed = 0
        member_names: dict[str, str] = {}
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = _csv_member_path(member.filename, preserve_paths=True)
            if relative is None:
                continue
            relative_name = relative.as_posix()
            path_key = _archive_path_key(relative)
            previous_name = member_names.get(path_key)
            if previous_name is not None:
                raise DatasetManagerError(
                    "Duplicate CSV archive member paths after filesystem "
                    f"normalization: {previous_name!r} and {relative_name!r}"
                )
            member_names[path_key] = relative_name
            total_uncompressed += member.file_size
            if total_uncompressed > MAX_CIC_DDOS2019_UNCOMPRESSED_BYTES:
                raise DatasetManagerError("CIC-DDoS2019 archive expands beyond the 30 GB limit")
            csv_members.append((member, relative_name))
        if not csv_members:
            raise DatasetManagerError("Archive contains no CSV files")

    initialize_store(store_dir)
    store = ensure_store_dirs(store_dir)
    required_space = source_archive.stat().st_size + total_uncompressed + 512 * 1024 * 1024
    if shutil.disk_usage(store).free < required_space:
        raise DatasetManagerError(
            f"Insufficient free space: need at least {required_space:,} bytes "
            "for archive copy, extraction, and safety margin"
        )

    partial_path = store / "downloads" / f".{source_id}-{uuid.uuid4().hex}.partial"
    created_archive = False
    created_extraction = False
    registered = False
    try:
        archive_sha256, copied_size = _copy_with_sha256(source_archive, partial_path)
        if copied_size != source_archive.stat().st_size:
            raise DatasetManagerError("Archive changed while being copied; import was stopped")
        dataset_id = f"{source_id}-{archive_sha256[:16]}"
        connection = connect(store_dir)
        try:
            existing = connection.execute(
                "SELECT sha256 FROM datasets WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        finally:
            connection.close()
        if existing:
            partial_path.unlink(missing_ok=True)
            if existing["sha256"] != archive_sha256:
                raise DatasetManagerError("Dataset ID hash-prefix collision detected")
            return {
                "status": "skipped_duplicate",
                "dataset_id": dataset_id,
                "sha256": archive_sha256,
                "sha256_provenance": "computed_locally",
            }

        stored_archive = store / "downloads" / f"{dataset_id}.zip"
        if stored_archive.exists():
            if file_sha256(stored_archive) != archive_sha256:
                raise DatasetManagerError(f"Existing archive hash mismatch: {stored_archive}")
            partial_path.unlink(missing_ok=True)
        else:
            partial_path.replace(stored_archive)
            created_archive = True

        extraction_dir = store / "extracted" / dataset_id
        if extraction_dir.exists():
            raise DatasetManagerError(f"Refusing to overwrite existing extraction: {extraction_dir}")
        staging_dir = store / "extracted" / f".staging-{dataset_id}-{uuid.uuid4().hex}"
        extracted_hashes: dict[str, str] = {}
        try:
            extracted = safe_extract_zip(
                stored_archive,
                staging_dir,
                store,
                preserve_paths=True,
                max_uncompressed_bytes=MAX_CIC_DDOS2019_UNCOMPRESSED_BYTES,
                file_hashes=extracted_hashes,
                progress=progress,
            )
            staging_dir.replace(extraction_dir)
            created_extraction = True
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            raise

        from dataset_manager.registry import source_by_id
        from dataset_manager.splits import role_for_filename, write_split_policy

        spec = source_by_id(source_id)
        file_manifest = []
        for staged_path in extracted:
            relative_name = staged_path.relative_to(staging_dir).as_posix()
            role = role_for_filename(relative_name, spec)
            path = extraction_dir.joinpath(*PurePosixPath(relative_name).parts)
            file_manifest.append({
                "relative_name": relative_name,
                "byte_size": path.stat().st_size,
                "sha256": extracted_hashes[relative_name],
                "role": role,
            })

        manifest = {
            "source_id": source_id,
            "official_page": spec.official_page,
            "license_terms": spec.license_name,
            "citation": (
                "Iman Sharafaldin, Arash Habibi Lashkari, Saqib Hakak, and Ali A. "
                'Ghorbani, "Developing Realistic Distributed Denial of Service '
                '(DDoS) Attack Dataset and Taxonomy," IEEE 53rd International '
                "Carnahan Conference on Security Technology, 2019."
            ),
            "archive_name": source_archive.name,
            "archive_sha256": archive_sha256,
            "archive_sha256_provenance": "computed_locally_from_user_supplied_archive",
            "publisher_checksum": None,
            "dataset_id": dataset_id,
            "files": file_manifest,
            "split_policy": {
                "train": [row["relative_name"] for row in file_manifest if row["role"] == "train"],
                "validation": [
                    row["relative_name"] for row in file_manifest if row["role"] == "validation"
                ],
                "test": [row["relative_name"] for row in file_manifest if row["role"] == "test"],
                "unassigned": [
                    row["relative_name"] for row in file_manifest if row["role"] == "unassigned"
                ],
            },
        }
        (extraction_dir / "_dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        connection = connect(store_dir)
        try:
            connection.execute(
                """
                INSERT INTO datasets (
                    dataset_id, source_id, version, origin, status, byte_size,
                    sha256, license_decision, store_path, created_at
                ) VALUES (?, ?, ?, 'user_supplied_external', 'imported', ?, ?, NULL, ?, ?)
                """,
                (
                    dataset_id,
                    source_id,
                    f"local-sha256:{archive_sha256}",
                    copied_size,
                    archive_sha256,
                    str(stored_archive),
                    utc_now(),
                ),
            )
            for row in file_manifest:
                path = extraction_dir.joinpath(*PurePosixPath(row["relative_name"]).parts)
                connection.execute(
                    """
                    INSERT INTO dataset_files (
                        dataset_id, relative_name, absolute_path, byte_size, sha256, row_count, role
                    ) VALUES (?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        dataset_id,
                        row["relative_name"],
                        str(path),
                        row["byte_size"],
                        row["sha256"],
                        row["role"],
                    ),
                )
            write_split_policy(connection, dataset_id, spec)
            add_event(
                connection,
                "import_archive",
                json.dumps({
                    "dataset_id": dataset_id,
                    "archive": source_archive.name,
                    "sha256": archive_sha256,
                    "sha256_provenance": "computed_locally",
                    "publisher_checksum": None,
                }),
            )
            connection.commit()
            registered = True
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        return {
            "status": "imported",
            "dataset_id": dataset_id,
            "sha256": archive_sha256,
            "sha256_provenance": "computed_locally_from_user_supplied_archive",
            "publisher_checksum": None,
            "archive_path": str(stored_archive),
            "extraction_path": str(extraction_dir),
            "file_count": len(file_manifest),
            "files": file_manifest,
        }
    except Exception:
        partial_path.unlink(missing_ok=True)
        if not registered:
            if created_extraction and extraction_dir.exists():
                shutil.rmtree(extraction_dir)
            if created_archive and stored_archive.exists():
                stored_archive.unlink()
        raise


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
