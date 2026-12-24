"""Fast synthetic-data tests for controlled_experiment_v1/run_raw78_control.py."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from controlled_experiment_v1 import run_raw78_control as exp  # noqa: E402


def _make_csv(path: Path, rows: list[dict], feature_cols: list[str]) -> None:
    df = pd.DataFrame(rows, columns=feature_cols + ["Label"])
    df.to_csv(path, index=False)


def _row(vals: list[float], label: str, feature_cols: list[str]) -> dict:
    data = {col: val for col, val in zip(feature_cols, vals)}
    data["Label"] = label
    return data


def test_refuses_protected_test_filenames():
    with pytest.raises(RuntimeError, match="protected test file"):
        exp.assert_not_protected_test_file("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    with pytest.raises(RuntimeError, match="protected test file"):
        exp.assert_not_protected_test_file("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    # Allowed days do not raise
    exp.assert_not_protected_test_file("Monday-WorkingHours.pcap_ISCX.csv")
    exp.assert_not_protected_test_file("Wednesday-workingHours.pcap_ISCX.csv")


def test_canonical_hashing_normalizes_neg_zero_and_inf():
    cols = ["f1", "f2"]
    df = pd.DataFrame([
        {"f1": "-0.0", "f2": "inf"},
        {"f1": "0.0", "f2": "-inf"},
        {"f1": "0", "f2": "nan"},
        {"f1": "1.5", "f2": "2.0"},
    ])
    arr = exp.to_canonical_float64(df, cols)
    sigs = exp.hash_feature_rows(arr)
    assert sigs[0] == sigs[1] == sigs[2]
    assert sigs[3] != sigs[0]


def test_prepare_splits_removes_overlap_reports_collisions_and_preserves_natural_val(tmp_path):
    cols = ["f1", "f2"]
    mon = tmp_path / "Monday-WorkingHours.pcap_ISCX.csv"
    tue = tmp_path / "Tuesday-WorkingHours.pcap_ISCX.csv"
    wed = tmp_path / "Wednesday-workingHours.pcap_ISCX.csv"

    # Monday: 5 unique BENIGN + 1 duplicate + 1 row that overlaps Wed
    _make_csv(mon, [
        _row([1, 1], "BENIGN", cols),
        _row([1, 1], "BENIGN", cols),  # within-train duplicate
        _row([2, 2], "BENIGN", cols),
        _row([3, 3], "BENIGN", cols),
        _row([4, 4], "BENIGN", cols),
        _row([99, 99], "BENIGN", cols),  # overlaps Wed BENIGN
    ], cols)

    # Tuesday: 4 unique BENIGN + 2 Brute Force + 1 conflicting-label collision inside train
    _make_csv(tue, [
        _row([10, 10], "BENIGN", cols),
        _row([11, 11], "BENIGN", cols),
        _row([12, 12], "BENIGN", cols),
        _row([13, 13], "BENIGN", cols),
        _row([50, 50], "FTP-Patator", cols),
        _row([51, 51], "SSH-Patator", cols),
        _row([77, 77], "BENIGN", cols),
        _row([77, 77], "FTP-Patator", cols),  # conflicting label inside train!
    ], cols)

    # Wednesday: natural imbalance (5 benign, 2 DoS) + 1 overlap with Mon + 1 conflicting-label collision
    _make_csv(wed, [
        _row([99, 99], "BENIGN", cols),  # exact overlap with Mon
        _row([100, 1], "BENIGN", cols),
        _row([100, 2], "BENIGN", cols),
        _row([100, 3], "BENIGN", cols),
        _row([100, 4], "BENIGN", cols),
        _row([100, 5], "BENIGN", cols),
        _row([200, 1], "DoS Hulk", cols),
        _row([200, 2], "DoS GoldenEye", cols),
        _row([88, 88], "BENIGN", cols),
        _row([88, 88], "DoS Hulk", cols),  # conflicting label inside val!
    ], cols)

    data = exp.prepare_splits(
        train_paths=[mon, tue],
        validation_paths=[wed],
        feature_columns=cols,
        benign_per_day=3,
        random_state=42,
    )
    audit = data["audit"]

    # Stratified BENIGN sampling: 3 Mon + 3 Tue = 6, plus 2 unique Brute Force
    assert audit["sampling"]["benign_sampled_by_day"] == {
        "Monday-WorkingHours.pcap_ISCX.csv": 3,
        "Tuesday-WorkingHours.pcap_ISCX.csv": 3,
    }
    assert audit["train_sampled_counts"]["binary"] == {"BENIGN": 6, "MALICIOUS": 2}
    assert audit["conflicting_label_collisions"]["within_train_unique_sigs"] == 1
    assert audit["conflicting_label_collisions"]["within_validation_unique_sigs"] == 1
    assert audit["deduplication"]["validation_removed_train_overlap_unique_sigs"] == 1
    assert audit["deduplication"]["final_train_validation_overlap"] == 0

    # Natural Wednesday distribution preserved: 5 BENIGN, 2 MALICIOUS (not balanced!)
    assert audit["sampling"]["validation_balanced"] is False
    assert audit["validation_natural_counts_after_overlap_removal"]["binary"] == {
        "BENIGN": 5,
        "MALICIOUS": 2,
    }


def test_threshold_sweep_respects_fpr_budgets():
    y = np.array(["BENIGN"] * 100 + ["MALICIOUS"] * 20)
    # Scores: 1 FP at 0.85 (FPR=0.01), 2 more FPs at 0.55 (FPR=0.03), 10 TPs at 0.90, 8 TPs at 0.50
    scores = np.array(
        [0.85] * 1 + [0.55] * 2 + [0.10] * 97
        + [0.90] * 10 + [0.50] * 8 + [0.05] * 2
    )
    sweep_df, primary, secondary, default_050 = exp.sweep_thresholds(y, scores)

    assert len(sweep_df) == 99
    assert primary["constraint_satisfied"] is True
    assert primary["false_positive_rate"] <= 0.01
    assert primary["threshold"] == 0.90
    assert primary["true_positives"] == 10
    assert primary["false_positives"] == 0

    assert secondary["constraint_satisfied"] is True
    assert secondary["false_positive_rate"] <= 0.05
    assert secondary["threshold"] == 0.50
    assert secondary["true_positives"] == 18
    assert secondary["f1"] > primary["f1"]

    assert default_050["threshold"] == 0.50
    assert default_050["true_positives"] == 18
    assert default_050["false_positives"] == 3


def test_load_feature_columns_rejects_excluded_or_wrong_count(tmp_path):
    bad = tmp_path / "bad_cols.json"
    bad.write_text(json.dumps(["f1", "Label"]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected 78"):
        exp.load_feature_columns(bad)

    bad78 = tmp_path / "bad78_cols.json"
    bad78.write_text(json.dumps([f"f{i}" for i in range(77)] + ["Label"]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="excluded columns"):
        exp.load_feature_columns(bad78)


def test_evaluate_once_enforces_single_shot_lock(tmp_path, monkeypatch):
    from joblib import dump
    from controlled_experiment_v1 import evaluate_once as ev

    base_cols = [f"f{i}" for i in range(78)]
    feat_path = tmp_path / "base_features.json"
    feat_path.write_text(json.dumps(base_cols), encoding="utf-8")

    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    model = exp.create_extratrees80_pipeline(n_estimators=4, random_state=42, n_jobs=1)
    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(20, 78))
    y_tr = np.array(["BENIGN"] * 10 + ["MALICIOUS"] * 10)
    model.fit(x_tr, y_tr)

    model_path = exp_dir / "model.joblib"
    dump(model, model_path)
    model_feat_path = exp_dir / "feature_columns.json"
    model_feat_path.write_text(json.dumps(base_cols), encoding="utf-8")
    sigs_path = exp_dir / "seen_feature_signatures.txt"
    sigs_path.write_text("", encoding="utf-8")

    lock_cfg = {
        "experiment_id": "synth_lock_test",
        "candidate": "synth_lock_test",
        "model_path": str(model_path),
        "model_sha256": exp.file_sha256(model_path),
        "feature_columns_path": str(model_feat_path),
        "feature_columns_sha256": exp.file_sha256(model_feat_path),
        "seen_feature_signatures_path": str(sigs_path),
        "score_direction": "probability",
        "primary_threshold_fpr_le_1pct": 0.50,
        "secondary_threshold_fpr_le_5pct": 0.30,
    }
    (exp_dir / "locked_config.json").write_text(json.dumps(lock_cfg), encoding="utf-8")

    test_dir = tmp_path / "test_data"
    test_dir.mkdir()
    test_csv = test_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    rows = [
        _row(rng.normal(size=78).tolist(), "BENIGN" if i < 5 else "DDoS", base_cols)
        for i in range(10)
    ]
    _make_csv(test_csv, rows, base_cols)
    manifest_dir = tmp_path / "cic-ids2017-manifest"
    manifest_dir.mkdir()
    (manifest_dir / "import_manifest.json").write_text(
        json.dumps({"source_hashes": {test_csv.name: exp.file_sha256(test_csv)}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(ev, "DATA_DIR", manifest_dir)
    monkeypatch.setattr(ev, "BASELINE_REPORT_PATH", tmp_path / "no_baseline.json")
    monkeypatch.setattr(ev, "CIC_REPORT_PATH", tmp_path / "no_cic_report.json")
    monkeypatch.setattr(ev, "IMPROVEMENTS_REPORT_PATH", tmp_path / "no_improvements.json")

    load_unique_test = ev._load_unique_test

    def assert_reserved_before_test_rows(*args, **kwargs):
        sentinel_path = exp_dir / "test_evaluation_lock.json"
        assert json.loads(sentinel_path.read_text(encoding="utf-8"))["status"] == "evaluation_started"
        return load_unique_test(*args, **kwargs)

    monkeypatch.setattr(ev, "_load_unique_test", assert_reserved_before_test_rows)
    report = ev.evaluate_locked_experiment(
        exp_dir,
        original_dir=test_dir,
        base_features_path=feat_path,
        verify_baseline=False,
        test_file_names=(test_csv.name,),
    )
    assert report["single_shot_lock_applied"] is True
    assert report["test_audit"]["evaluated_unique_rows"] == 10
    assert (exp_dir / "test_evaluation_lock.json").exists()

    with pytest.raises(RuntimeError, match="Single-shot lock already triggered"):
        ev.evaluate_locked_experiment(
            exp_dir,
            original_dir=test_dir,
            base_features_path=feat_path,
            verify_baseline=False,
            test_file_names=(test_csv.name,),
        )


def test_single_shot_lock_reservation_is_atomic(tmp_path):
    from controlled_experiment_v1 import evaluate_once as ev

    sentinel_path = tmp_path / "test_evaluation_lock.json"
    barrier = Barrier(2)

    def reserve():
        barrier.wait()
        try:
            ev._reserve_single_shot_lock(sentinel_path)
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: reserve(), range(2)))

    assert sorted(results) == [False, True]
    assert json.loads(sentinel_path.read_text(encoding="utf-8"))["status"] == "evaluation_started"
