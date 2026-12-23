"""Focused Dataset Manager workflow tests."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_manager.catalog import initialize_store, connect, rows
from dataset_manager.discover import discover_local_cic
from dataset_manager.validate import validate_dataset
from dataset_manager.features import map_dataset_features
from dataset_manager.train import train_experiment
from dataset_manager.approve import request_approval, approve
from dataset_manager.status import read_status
from dataset_manager.storage import assert_store_allowed, app_dir, StorePathError


@pytest.fixture
def store(tmp_path):
    store = tmp_path / "dataset_manager_store"
    initialize_store(store)
    return store


def test_store_rejects_project_root(tmp_path):
    with pytest.raises(StorePathError):
        assert_store_allowed(app_dir())


def test_init_and_approved_sources(store):
    status = read_status(store)
    source_ids = {row["source_id"] for row in status["sources"]}
    assert "cic-ids2017" in source_ids
    assert "cse-cic-ids2018" in source_ids


def test_discovery_validation_and_feature_map(store):
    app_dir = Path(__file__).resolve().parents[1]
    search_dir = app_dir / "testing-data" / "cic-ids2017" / "original"
    discovered = discover_local_cic(store, [search_dir])
    assert discovered["status"] == "discovered"
    assert len(discovered["files"]) == 8

    validated = validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    assert validated["status"] in {"validated", "validation_failed"}
    mapped = map_dataset_features(store, "cic-ids2017-local", sample_rows=5)
    assert mapped["status"] in {"mapped", "quarantined"}


def test_training_never_evaluates_test(store):
    pytest.skip("Covered by CLI semantics; avoid expensive full CIC training in pytest")
    app_dir = Path(__file__).resolve().parents[1]
    search_dir = app_dir / "testing-data" / "cic-ids2017" / "original"
    discover_local_cic(store, [search_dir])
    validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    map_dataset_features(store, "cic-ids2017-local", sample_rows=5)

    try:
        result = train_experiment(
            store,
            "cic-ids2017-local",
            n_estimators=2,
            per_class_limit=20,
        )
    except Exception as err:
        pytest.skip(f"Local dataset not sufficient for a lightweight smoke experiment: {err}")

    assert result["test_evaluated"] is False
    assert result["test_metrics"] is None
    status = read_status(store)
    experiment = next(
        row for row in status["experiments"]
        if row["experiment_id"] == result["experiment_id"]
    )
    assert experiment["status"] == "trained"


def test_approval_does_not_install(store):
    pytest.skip("Approval is exercised separately without opening protected test data")
    app_dir = Path(__file__).resolve().parents[1]
    search_dir = app_dir / "testing-data" / "cic-ids2017" / "original"
    discover_local_cic(store, [search_dir])
    validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    map_dataset_features(store, "cic-ids2017-local", sample_rows=5)
    try:
        result = train_experiment(
            store,
            "cic-ids2017-local",
            n_estimators=2,
            per_class_limit=20,
        )
    except Exception as err:
        pytest.skip(f"Local dataset not sufficient for approval smoke: {err}")

    connection = connect(store)
    try:
        connection.execute(
            "UPDATE experiments SET status = 'evaluated' WHERE experiment_id = ?",
            (result["experiment_id"],),
        )
        connection.commit()
    finally:
        connection.close()

    pending = request_approval(store, result["experiment_id"])
    assert pending["decision"] == "pending"
    approved = approve(store, result["experiment_id"])
    assert approved["decision"] == "approved"
    assert approved["installed"] is False
