"""Unit tests for soc_health.py and dual-layer fusion logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import soc_health  # noqa: E402
import triage  # noqa: E402
from controlled_experiment_v1 import run_dual_layer as dl  # noqa: E402


def test_sanitize_csv_cell_blocks_formula_prefixes():
    assert soc_health.sanitize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert soc_health.sanitize_csv_cell("+1+1") == "'+1+1"
    assert soc_health.sanitize_csv_cell("-2+3") == "'-2+3"
    assert soc_health.sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert soc_health.sanitize_csv_cell("Normal analyst note") == "Normal analyst note"
    assert soc_health.sanitize_csv_cell(None) == ""


def test_export_cases_csv_neutralizes_formula_injection(tmp_path):
    alerts = triage.load_alerts()
    cases_path = tmp_path / "cases.csv"
    reviews_path = tmp_path / "reviews.csv"
    triage.create_case("=HYPERLINK('http://evil')", "Analyst 1", ["A004"], alerts, path=cases_path)
    triage.save_review("A004", "True Positive", "+cmd|test", path=reviews_path)

    exported = triage.export_cases_csv(
        triage.load_cases(cases_path),
        alerts,
        triage.load_reviews(reviews_path),
    )
    assert exported.iloc[0]["case_title"].startswith("'=")
    assert exported.iloc[0]["note"].startswith("'+")


def test_verify_model_integrity_detects_missing_and_mismatch(tmp_path):
    missing = soc_health.verify_model_integrity(
        model_path=tmp_path / "missing.joblib",
        features_path=tmp_path / "missing.json",
    )
    assert missing["ok"] is False
    assert missing["status"] == "missing_model"

    fake_model = tmp_path / "model.joblib"
    fake_model.write_bytes(b"abc123")
    fake_feats = tmp_path / "features.json"
    fake_feats.write_text(json.dumps(["f1", "f2"]), encoding="utf-8")

    mismatch = soc_health.verify_model_integrity(
        model_path=fake_model,
        features_path=fake_feats,
        expected_sha256="0" * 64,
    )
    assert mismatch["ok"] is False
    assert mismatch["status"] == "hash_mismatch"

    valid = soc_health.verify_model_integrity(
        model_path=fake_model,
        features_path=fake_feats,
        expected_sha256=soc_health.file_sha256(fake_model),
    )
    assert valid["ok"] is True
    assert valid["status"] == "verified"
    assert valid["feature_count"] == 2


def test_readiness_checklist_stays_honest():
    report = soc_health.readiness_checklist({
        "ok": True,
        "message": "ok",
    })
    assert report["production_ready"] is False
    statuses = {row["control"]: row["status"] for row in report["controls"]}
    assert statuses["CSV formula-injection defense (CWE-1236)"] == "pass"
    assert statuses["Authentication / RBAC / multi-user locking"] == "missing"


def test_dual_layer_or_fusion_and_benign_quantile():
    y = np.array(["BENIGN"] * 200 + ["MALICIOUS"] * 4)
    l1 = np.array(np.linspace(0.0, 1.0, 200).tolist() + [0.999, 0.0, 0.999, 0.0])
    l2 = np.array(np.linspace(0.0, 1.0, 200).tolist() + [0.0, 0.999, 0.0, 0.999])

    thr1 = dl.pick_threshold_at_fpr(l1, y, max_fpr=0.05)
    thr2 = dl.pick_threshold_at_fpr(l2, y, max_fpr=0.05)
    fused, f1, f2 = dl.fuse_or_policy(l1, thr1, l2, thr2)
    assert f1[-4:].tolist() == [True, False, True, False]
    assert f2[-4:].tolist() == [False, True, False, True]
    assert fused[-4:].tolist() == [True, True, True, True]
