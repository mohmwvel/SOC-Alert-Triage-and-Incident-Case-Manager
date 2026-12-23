"""Store paths and file hashes. New files are confined to the store."""

from __future__ import annotations

import hashlib
from pathlib import Path

from dataset_manager.errors import StorePathError

APP_DIR = Path(__file__).resolve().parent.parent


def app_dir() -> Path:
    return APP_DIR


def default_store_dir() -> Path:
    return app_dir() / "dataset_manager_store"


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def assert_store_allowed(store_dir: Path, app_directory: Path | None = None) -> Path:
    """Refuse a store that contains, or sits inside, live SOC data."""
    application = (app_directory or app_dir()).resolve()
    store = Path(store_dir).resolve()
    if store in {application, application.parent}:
        raise StorePathError("The store must be its own directory, not the project root.")
    protected = [
        application / "testing-data",
        application / "data",
        application.parent / "MachineLearningCVE",
    ]
    for folder in protected:
        if store == folder or _is_inside(store, folder) or _is_inside(folder, store):
            raise StorePathError(f"Store collides with protected data: {folder}")
    return store


def ensure_store_dirs(store_dir: Path, app_directory: Path | None = None) -> Path:
    store = assert_store_allowed(store_dir, app_directory)
    for relative in ("downloads", "extracted", "experiments", "baselines/immutable"):
        (store / relative).mkdir(parents=True, exist_ok=True)
    return store


def assert_inside_store(path: Path, store_dir: Path) -> Path:
    store = assert_store_allowed(store_dir)
    resolved = Path(path).resolve()
    if resolved != store and not _is_inside(resolved, store):
        raise StorePathError(f"Refusing to write outside the store: {resolved}")
    return resolved


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
