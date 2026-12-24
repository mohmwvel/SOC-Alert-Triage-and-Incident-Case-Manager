"""Synthetic tests for the isolated CIC-DDoS2019 binary experiment."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_manager import ddos_binary_experiment as experiment
from dataset_manager.ddos_binary_experiment import (
    CLASS_ORDER,
    _evaluate_predictions,
    _stratified_indices,
    _stream_sample_csvs,
)
from dataset_manager.errors import DatasetManagerError


def _write_fixture(path: Path, labels: list[str]) -> list[str]:
    feature_columns = [f"f{index}" for index in range(78)]
    frame = pd.DataFrame(
        np.arange(len(labels) * len(feature_columns), dtype=float).reshape(
            len(labels), len(feature_columns)
        ),
        columns=feature_columns,
    )
    frame["Label"] = labels
    frame.to_csv(path, index=False)
    return feature_columns


def test_stream_sampler_applies_caps_and_is_deterministic(tmp_path):
    labels = (
        ["BENIGN"] * 9
        + ["DrDoS_DNS"] * 7
        + ["WebDDoS"] * 6
    )
    source = tmp_path / "fixture.csv"
    features = _write_fixture(source, labels)
    file_info = [{"relative_name": "01-12/fixture.csv", "path": source}]
    caps = {label: 20 for label in CLASS_ORDER}
    caps.update({"BENIGN": 5, "DrDoS_DNS": 6, "WebDDoS": 5})

    first = _stream_sample_csvs(
        file_info,
        features,
        caps=caps,
        required_labels=("BENIGN", "DrDoS_DNS", "WebDDoS"),
        chunk_size=4,
        random_state=7,
    )
    second = _stream_sample_csvs(
        file_info,
        features,
        caps=caps,
        required_labels=("BENIGN", "DrDoS_DNS", "WebDDoS"),
        chunk_size=4,
        random_state=7,
    )

    assert first["sample_counts"]["BENIGN"] == 5
    assert first["sample_counts"]["DrDoS_DNS"] == 6
    assert first["sample_counts"]["WebDDoS"] == 5
    assert first["sample_counts"] == second["sample_counts"]
    np.testing.assert_array_equal(first["features"], second["features"])
    np.testing.assert_array_equal(first["raw_labels"], second["raw_labels"])
    assert first["rows_scanned"] == len(labels)


def test_stream_sampler_rejects_unknown_attack_label(tmp_path):
    source = tmp_path / "unknown.csv"
    features = _write_fixture(source, ["BENIGN", "Portmap"])
    caps = {label: 10 for label in CLASS_ORDER}

    with pytest.raises(DatasetManagerError, match="Unsupported CIC-DDoS2019 labels"):
        _stream_sample_csvs(
            [{"relative_name": "01-12/unknown.csv", "path": source}],
            features,
            caps=caps,
            chunk_size=1,
        )


def test_stratified_split_preserves_each_attack_family():
    labels = np.array(
        ["BENIGN"] * 20 + ["DrDoS_DNS"] * 10 + ["WebDDoS"] * 10,
        dtype=object,
    )

    train_indices, validation_indices = _stratified_indices(labels, random_state=23)

    for family in ("BENIGN", "DrDoS_DNS", "WebDDoS"):
        assert np.count_nonzero(labels[train_indices] == family) > 0
        assert np.count_nonzero(labels[validation_indices] == family) > 0
    assert len(train_indices) + len(validation_indices) == len(labels)


def test_metrics_use_malicious_probability_class_and_report_family_recall():
    y_true = np.array(["BENIGN", "BENIGN", "MALICIOUS", "MALICIOUS"])
    probabilities = np.array([
        [0.1, 0.9],
        [0.2, 0.8],
        [0.7, 0.3],
        [0.9, 0.1],
    ])
    metrics = _evaluate_predictions(
        y_true,
        probabilities,
        ["MALICIOUS", "BENIGN"],
        np.array(["BENIGN", "BENIGN", "DrDoS_DNS", "WebDDoS"]),
    )

    assert metrics["malicious_probability_index"] == 0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert metrics["false_positive_rate"] == 0
    assert metrics["per_attack_family"]["DrDoS_DNS"]["recall"] == 1
    assert metrics["per_attack_family"]["WebDDoS"]["recall"] == 1


def test_experiment_writes_isolated_validation_artifacts(tmp_path, monkeypatch):
    labels = [
        label
        for label in CLASS_ORDER
        for _ in range(20 if label == "BENIGN" else 10)
    ]
    source = tmp_path / "synthetic.csv"
    feature_columns = _write_fixture(source, labels)
    relative_name = "01-12/synthetic.csv"
    inventory = {
        "counts": {label: labels.count(label) for label in set(labels)},
        "rows_by_file": {relative_name: len(labels)},
        "total_rows": len(labels),
    }
    file_info = {
        "relative_name": relative_name,
        "path": source,
        "role": "test",
        "row_count": len(labels),
    }
    store_path = tmp_path / "store"

    def fake_verify(store_dir, dataset_id):
        assert store_dir == store_path
        assert dataset_id == experiment.DATASET_ID
        return {
            "dataset_id": dataset_id,
            "archive_sha256": "a" * 64,
            "files": {relative_name: "b" * 64},
        }

    def fake_context(store_dir, dataset_id):
        assert store_dir == store_path
        assert dataset_id == experiment.DATASET_ID
        return {"files": [file_info], "inventory": inventory}

    def fake_feature_contract(app_dir):
        assert app_dir == tmp_path
        return feature_columns, "c" * 64

    monkeypatch.setattr(experiment, "verify_registered_dataset_integrity", fake_verify)
    monkeypatch.setattr(experiment, "_read_dataset_context", fake_context)
    monkeypatch.setattr(experiment, "_read_feature_contract", fake_feature_contract)

    result = experiment.run_experiment(
        store_dir=store_path,
        output_root=tmp_path / "experiments",
        app_dir=tmp_path,
        chunk_size=25,
        n_jobs=1,
    )

    output = Path(result["experiment_dir"])
    assert result["status"] == "development_validation_only"
    assert result["independent_test"] is False
    assert result["candidate_count"] == 3
    assert not (store_path / "catalog.sqlite").exists()
    assert {path.name for path in output.iterdir()} == {
        "configuration.json",
        "feature_columns.json",
        "model.joblib",
        "validation_metrics.json",
    }
    metrics = json.loads((output / "validation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["independent_test"] is False
    assert metrics["split"]["method"] == "stratified 80/20 by raw label family"
