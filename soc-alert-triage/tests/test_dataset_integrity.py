import importlib
import json
import joblib
import sqlite3
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_manager.catalog import connect, utc_now
from dataset_manager.download import import_local_archive
from dataset_manager.errors import DatasetManagerError
from dataset_manager.evaluate import evaluate_experiment
from dataset_manager.external_evaluation import evaluate_frozen_baseline
from dataset_manager.integrity import (
    verify_json_hash_manifest,
    verify_registered_dataset_integrity,
)
from dataset_manager.storage import file_sha256


def _import_test_archive(tmp_path: Path) -> tuple[Path, str, Path, Path]:
    store = tmp_path / "store"
    archive_path = tmp_path / "source.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("01-12/test.csv", "test-only fixture bytes\n")
    imported = import_local_archive(store, "cic-ddos2019", archive_path)
    extraction = Path(imported["extraction_path"])
    csv_path = extraction / "01-12" / "test.csv"
    return store, imported["dataset_id"], extraction, csv_path


def test_registered_archive_and_extracted_csv_verify_without_parsing_rows(tmp_path):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)

    verified = verify_registered_dataset_integrity(store, dataset_id)

    assert verified["files"]["01-12/test.csv"] == file_sha256(csv_path)
    assert verified["archive_sha256"]


def test_integrity_rejects_missing_registered_csv(tmp_path):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)
    csv_path.unlink()

    with pytest.raises(DatasetManagerError, match="CSVs are missing"):
        verify_registered_dataset_integrity(store, dataset_id)


def test_integrity_rejects_modified_registered_csv(tmp_path):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)
    csv_path.write_bytes(b"modified fixture bytes\n")

    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        verify_registered_dataset_integrity(store, dataset_id)


def test_integrity_rejects_replaced_registered_csv(tmp_path):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)
    replacement = csv_path.with_suffix(".replacement")
    replacement.write_bytes(b"replacement fixture bytes\n")
    replacement.replace(csv_path)

    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        verify_registered_dataset_integrity(store, dataset_id)


def test_integrity_rejects_replaced_registered_csv_path(tmp_path):
    store, dataset_id, extraction, _ = _import_test_archive(tmp_path)
    replacement = extraction / "01-12" / "replacement.bin"
    replacement.write_bytes(b"replacement fixture bytes\n")
    connection = sqlite3.connect(store / "catalog.sqlite")
    try:
        connection.execute(
            "UPDATE dataset_files SET absolute_path = ? WHERE dataset_id = ?",
            (str(replacement), dataset_id),
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(DatasetManagerError, match="replaced or relocated"):
        verify_registered_dataset_integrity(store, dataset_id)


def test_integrity_rejects_archive_manifest_disagreement(tmp_path):
    store, dataset_id, extraction, _ = _import_test_archive(tmp_path)
    manifest_path = extraction / "_dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetManagerError, match="manifest metadata"):
        verify_registered_dataset_integrity(store, dataset_id)


@pytest.mark.parametrize(
    ("first_name", "second_name"),
    [
        ("01-12/flows.csv", "01-12/FLOWS.csv"),
        ("01-12/café.csv", "01-12/cafe\u0301.csv"),
    ],
)
def test_archive_import_rejects_filesystem_colliding_csv_paths(
    tmp_path,
    first_name,
    second_name,
):
    archive_path = tmp_path / "colliding-paths.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(first_name, "first synthetic file")
        archive.writestr(second_name, "second synthetic file")

    store = tmp_path / "store"
    with pytest.raises(DatasetManagerError, match="Duplicate CSV archive member"):
        import_local_archive(store, "cic-ddos2019", archive_path)

    assert not (store / "catalog.sqlite").exists()


def test_generic_evaluation_checks_hashes_before_model_or_csv_loading(tmp_path, monkeypatch):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)
    csv_path.write_bytes(b"changed fixture bytes\n")
    experiment_id = "integrity-before-inference"
    artifact_dir = store / "experiments" / experiment_id
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "model.joblib").write_bytes(b"not a real model")
    (artifact_dir / "features.json").write_text('["x"]', encoding="utf-8")
    connection = connect(store)
    try:
        connection.execute(
            """
            INSERT INTO experiments (
                experiment_id, dataset_id, algorithm, parameters_json, status,
                artifact_dir, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                dataset_id,
                "fixture",
                "{}",
                "trained",
                str(artifact_dir),
                utc_now(),
            ),
        )
        connection.commit()
    finally:
        connection.close()

    monkeypatch.setattr(joblib, "load", lambda _: pytest.fail("model must not be loaded"))
    monkeypatch.setattr(
        "dataset_manager.evaluate.load_split",
        lambda *args, **kwargs: pytest.fail(
            f"CSV rows must not be loaded (args={len(args)}, kwargs={len(kwargs)})"
        ),
    )
    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        evaluate_experiment(store, experiment_id)


def test_external_evaluation_checks_hashes_before_dataset_inspection(tmp_path):
    store, dataset_id, _, csv_path = _import_test_archive(tmp_path)
    csv_path.write_bytes(b"changed fixture bytes\n")

    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        evaluate_frozen_baseline(store, dataset_id, chunk_size=1)


@pytest.mark.parametrize("module_name", ["model_comparison", "improve_soc_detection"])
def test_legacy_evaluation_hashes_inputs_before_csv_access(
    tmp_path,
    monkeypatch,
    module_name,
):
    module = importlib.import_module(module_name)
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    file_names = (*module.TRAIN_FILES, *module.VALIDATION_FILES, *module.TEST_FILES)
    source_hashes = {}
    for name in file_names:
        path = original_dir / name
        path.write_bytes(b"synthetic unopened fixture bytes")
        source_hashes[name] = file_sha256(path)

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "import_manifest.json").write_text(
        json.dumps({"source_hashes": source_hashes}),
        encoding="utf-8",
    )
    (original_dir / file_names[0]).write_bytes(b"changed fixture bytes")
    monkeypatch.setattr(module, "ORIGINAL_DIR", original_dir)
    monkeypatch.setattr(module, "DATA_DIR", data_dir)
    monkeypatch.setattr(module.pd, "read_csv", pytest.fail)
    monkeypatch.setattr(sys, "argv", [module_name])

    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        module.main()


def test_training_hashes_registered_files_before_csv_access(tmp_path, monkeypatch):
    store = tmp_path / "store"
    archive_path = tmp_path / "training-fixture.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("03-11/train.csv", "synthetic train fixture bytes")
        archive.writestr("01-12/test.csv", "synthetic test fixture bytes")
    imported = import_local_archive(store, "cic-ddos2019", archive_path)
    dataset_id = imported["dataset_id"]
    train_csv = Path(imported["extraction_path"]) / "03-11" / "train.csv"

    connection = connect(store)
    try:
        for check_name in ("license", "schema", "labels", "quality"):
            connection.execute(
                """
                INSERT INTO validations (dataset_id, check_name, result, details, created_at)
                VALUES (?, ?, 'pass', NULL, ?)
                """,
                (dataset_id, check_name, utc_now()),
            )
        connection.execute(
            """
            INSERT INTO feature_maps (dataset_id, source_column, canonical_column, decision, reason)
            VALUES (?, 'Flow Duration', 'Flow Duration', 'use', 'synthetic fixture')
            """,
            (dataset_id,),
        )
        connection.execute(
            """
            UPDATE split_policies SET validation_files_json = ?
            WHERE dataset_id = ?
            """,
            (json.dumps(["03-11/train.csv"]), dataset_id),
        )
        connection.commit()
    finally:
        connection.close()

    train_csv.write_bytes(b"modified synthetic train fixture")
    monkeypatch.setattr(
        "dataset_manager.train.load_split",
        pytest.fail,
    )
    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        from dataset_manager.train import train_experiment

        train_experiment(store, dataset_id, n_estimators=1)


def test_json_hash_manifest_rejects_missing_modified_and_replaced_inputs(tmp_path):
    data_path = tmp_path / "source.csv"
    data_path.write_bytes(b"expected bytes")
    manifest_path = tmp_path / "import_manifest.json"
    manifest_path.write_text(
        json.dumps({"source_hashes": {"source.csv": file_sha256(data_path)}}),
        encoding="utf-8",
    )

    assert verify_json_hash_manifest(
        {"source.csv": data_path},
        manifest_path,
        context="fixture",
    )["source.csv"] == file_sha256(data_path)

    data_path.unlink()
    with pytest.raises(DatasetManagerError, match="file is missing"):
        verify_json_hash_manifest(
            {"source.csv": data_path},
            manifest_path,
            context="fixture",
        )

    data_path.write_bytes(b"changed bytes")
    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        verify_json_hash_manifest(
            {"source.csv": data_path},
            manifest_path,
            context="fixture",
        )

    replacement_path = tmp_path / "replacement.csv"
    replacement_path.write_bytes(b"replacement bytes")
    replacement_path.replace(data_path)
    with pytest.raises(DatasetManagerError, match="SHA-256 mismatch"):
        verify_json_hash_manifest(
            {"source.csv": data_path},
            manifest_path,
            context="fixture",
        )
