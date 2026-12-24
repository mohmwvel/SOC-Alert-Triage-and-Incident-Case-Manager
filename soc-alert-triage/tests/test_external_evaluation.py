"""Synthetic tests for frozen external evaluation helpers."""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_manager.catalog import initialize_store
from dataset_manager.download import import_local_archive
from dataset_manager.errors import DatasetManagerError
from dataset_manager.external_evaluation import (
    ExternalAucAccumulator,
    _binary_confusion,
    _read_dataset_context,
    _score_csv_files,
    map_ground_truth,
)
from dataset_manager.validate import validate_dataset


class _FakeBinaryModel:
    classes_ = np.array(["BENIGN", "Brute Force"])

    def __init__(self):
        self.input_columns = None

    def predict_proba(self, features):
        self.input_columns = list(features.columns)
        malicious_probability = features["x"].to_numpy(dtype=float)
        return np.column_stack((1.0 - malicious_probability, malicious_probability))


def _import_small_ddos_archive(store: Path, tmp_path: Path, folder: str, csv_name: str, csv_text: str):
    archive_path = tmp_path / f"{folder}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{folder}/{csv_name}", csv_text)
    imported = import_local_archive(store, "cic-ddos2019", archive_path)
    validated = validate_dataset(store, imported["dataset_id"], sample_rows_per_file=10)
    assert validated["status"] == "validated"
    return imported["dataset_id"]


def test_ground_truth_mapping_keeps_unknown_labels_out_of_metrics():
    assert map_ground_truth(" benign ") == ("BENIGN", 0)
    assert map_ground_truth("DrDoS_DNS") == ("DrDoS_DNS", 1)
    assert map_ground_truth("") == (None, None)
    assert map_ground_truth("unrecognized") == (None, None)


def test_exact_external_auc_handles_ties_across_runs(tmp_path):
    accumulator = ExternalAucAccumulator(
        tmp_path / "sort",
        run_records=2,
        merge_fan_in=2,
        io_block_records=1,
    )
    accumulator.add(np.array([0.1, 0.4]), np.array([0, 1]))
    accumulator.add(np.array([0.4]), np.array([0]))
    accumulator.add(np.array([0.9]), np.array([1]))

    result = accumulator.finish()

    assert result["roc_auc"] == pytest.approx(0.875)
    assert result["pr_auc_average_precision"] == pytest.approx(5 / 6)
    assert result["valid_positive_scores"] == 2
    assert result["valid_negative_scores"] == 2


def test_exact_external_auc_scores_all_tied_as_half(tmp_path):
    accumulator = ExternalAucAccumulator(
        tmp_path / "all-tied",
        run_records=2,
        merge_fan_in=2,
        io_block_records=1,
    )
    accumulator.add(np.array([0.5, 0.5, 0.5]), np.array([0, 1, 1]))

    result = accumulator.finish()

    assert result["roc_auc"] == pytest.approx(0.5)
    assert result["pr_auc_average_precision"] == pytest.approx(2 / 3)


def test_chunk_scoring_uses_feature_order_and_counts_invalid_rows(tmp_path):
    csv_path = tmp_path / "small.csv"
    csv_path.write_text(
        "x,y,Label\n"
        "0.1,1,BENIGN\n"
        "0.9,2,DrDoS_DNS\n"
        "0.2,3,DrDoS_DNS\n"
        "0.8,,TFTP\n"
        "0.8,4,unknown\n"
        ",,DrDoS_DNS\n",
        encoding="utf-8",
    )
    model = _FakeBinaryModel()
    files = [{
        "relative_name": "01-12/small.csv",
        "path": csv_path,
        "row_count": 6,
    }]
    result = _score_csv_files(
        files,
        ["y", "x"],
        model,
        ["BENIGN", "Brute Force"],
        1,
        tmp_path / "scratch",
        chunk_size=2,
        expected_rows=6,
        expected_labels={
            "BENIGN": 1,
            "DrDoS_DNS": 3,
            "TFTP": 1,
            "unknown": 1,
        },
    )

    assert model.input_columns == ["y", "x"]
    assert result["metrics"]["confusion_matrix"]["rows_actual_columns_predicted"] == [
        [1, 0],
        [1, 2],
    ]
    assert result["metrics"]["precision"] == pytest.approx(1.0)
    assert result["metrics"]["recall"] == pytest.approx(2 / 3)
    assert result["metrics"]["f1"] == pytest.approx(0.8)
    assert result["metrics"]["false_positive_rate"] == pytest.approx(0.0)
    assert result["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert result["metrics"]["pr_auc_average_precision"] == pytest.approx(1.0)
    assert result["metrics"]["pr_auc"] == pytest.approx(1.0)
    assert result["metrics"]["predicted_malicious_count"] == 2
    assert result["metrics"]["positive_prevalence"] == pytest.approx(0.75)
    assert result["metrics"]["pr_auc_no_skill_baseline"] == pytest.approx(0.75)
    assert result["per_attack_recall"]["DrDoS_DNS"] == {
        "support": 2,
        "detected": 1,
        "missed": 1,
        "recall": 0.5,
    }
    assert result["per_attack_recall"]["TFTP"]["recall"] == 1.0
    assert result["row_accounting"]["rows_read"] == 6
    assert result["row_accounting"]["rows_scored"] == 5
    assert result["row_accounting"]["metric_rows"] == 4
    assert result["row_accounting"]["invalid_label_rows"] == 1
    assert result["row_accounting"]["all_features_invalid_rows"] == 1


def test_dataset_context_requires_only_test_files(tmp_path, monkeypatch):
    store = tmp_path / "store"
    initialize_store(store)
    dataset_id = _import_small_ddos_archive(
        store,
        tmp_path,
        "01-12",
        "test.csv",
        "Timestamp,Flow Duration,Label\n"
        "2018-12-01 10:00:00,20,DrDoS_DNS\n"
        "2018-12-01 10:01:00,30,BENIGN\n",
    )
    monkeypatch.setattr("dataset_manager.external_evaluation.EXPECTED_ROWS", 2)

    context = _read_dataset_context(store, dataset_id)

    assert context["dataset"]["status"] == "validated"
    assert context["files"][0]["role"] == "test"
    assert context["inventory"]["total_rows"] == 2


def test_dataset_context_rejects_training_files(tmp_path, monkeypatch):
    store = tmp_path / "store"
    initialize_store(store)
    dataset_id = _import_small_ddos_archive(
        store,
        tmp_path,
        "03-11",
        "train.csv",
        "Timestamp,Flow Duration,Label\n"
        "2018-11-03 10:00:00,20,Portmap\n",
    )
    monkeypatch.setattr("dataset_manager.external_evaluation.EXPECTED_ROWS", 1)

    with pytest.raises(DatasetManagerError, match="train or validation"):
        _read_dataset_context(store, dataset_id)


def test_binary_confusion_has_expected_label_orientation():
    result = _binary_confusion(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 0, 1]),
    )

    assert result["confusion_matrix"]["rows_actual_columns_predicted"] == [
        [1, 1],
        [1, 1],
    ]
