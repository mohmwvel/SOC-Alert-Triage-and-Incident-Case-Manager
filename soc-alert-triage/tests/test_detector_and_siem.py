"""Tests for centralized detector registry, provenance, SIEM adapters, and strict FPR."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import detector_service as ds  # noqa: E402
import siem_adapter as sa  # noqa: E402
import triage  # noqa: E402
from controlled_experiment_v1 import run_dual_layer as dl  # noqa: E402


def test_default_detector_is_baseline_and_experimental_is_off():
    default_list = ds.list_detectors(include_experimental=False)
    assert [d.detector_id for d in default_list] == [ds.DEFAULT_DETECTOR_ID]
    assert ds.get_detector_spec(ds.DEFAULT_DETECTOR_ID).enabled_by_default is True
    assert ds.get_detector_spec(ds.EXPERIMENTAL_DUAL_LAYER_ID).enabled_by_default is False

    full_list = ds.list_detectors(include_experimental=True)
    assert ds.EXPERIMENTAL_ISOFOREST_ID in [d.detector_id for d in full_list]
    assert ds.EXPERIMENTAL_DUAL_LAYER_ID in [d.detector_id for d in full_list]


def test_unknown_detector_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown detector_id"):
        ds.get_detector_spec("nonexistent_detector")


def test_attach_provenance_populates_all_fields():
    df = pd.DataFrame([{"alert_id": "A1"}])
    enriched = ds.attach_provenance(
        df,
        detector_id="unit_test_det",
        model_version="v1",
        threshold_value="0.5",
        reason_value="unit test",
    )
    for col in (
        "detector",
        "model_version",
        "detection_score",
        "detection_threshold",
        "detection_timestamp",
        "detection_reason",
    ):
        assert col in enriched.columns
    assert enriched.iloc[0]["detector"] == "unit_test_det"
    assert enriched.iloc[0]["model_version"] == "v1"


def test_pick_threshold_at_fpr_strict_under_ties():
    # Create heavy score ties around the 99th percentile
    benign = np.array([0.0] * 985 + [0.5] * 10 + [0.9] * 5)
    y = np.array(["BENIGN"] * len(benign) + ["MALICIOUS"] * 10)
    scores = np.concatenate([benign, np.full(10, 0.95)])

    thr = dl.pick_threshold_at_fpr(scores, y, max_fpr=0.01)
    fpr = float((scores[y == "BENIGN"] >= thr).mean())
    assert fpr <= 0.01
    # All 10 malicious samples at 0.95 should still be caught
    assert int((scores[y == "MALICIOUS"] >= thr).sum()) == 10


def test_dual_layer_scoring_rejects_invalid_budget():
    with pytest.raises(ValueError, match="Unsupported dual-layer FPR budget"):
        ds.score_cic_chunk_dual_layer(pd.DataFrame(), {}, budget="99pct")


def test_isoforest_scoring_uses_locked_threshold_without_reading_labels():
    class FakeIsolationForest:
        def decision_function(self, frame):
            return frame["flow"].to_numpy()

    scored = ds.score_cic_chunk_isoforest(
        pd.DataFrame({"flow": [-0.5, 0.0], "Label": ["BENIGN", "DDoS"]}),
        {
            "model": FakeIsolationForest(),
            "features": ["flow"],
            "threshold": 0.1,
        },
    )

    assert scored["flagged"].tolist() == [True, False]
    assert scored.iloc[0]["event_type"] == "Suspicious Anomaly"
    assert "Label" not in scored.columns


def test_isoforest_candidate_bundle_integrity_when_artifacts_exist():
    model_path = (
        ds.TESTING_DIR / "controlled_experiment_v1" / "p1_ablations"
        / "isoforest_76_benign_only" / "model.joblib"
    )
    if not model_path.exists():
        pytest.skip("Optional validation-selected IsolationForest artifact is not present")

    bundle = ds.load_isoforest_bundle()

    assert len(bundle["features"]) == 76
    assert bundle["threshold"] == ds.EXPECTED_ISOFOREST_THRESHOLD
    assert hasattr(bundle["model"], "decision_function")


def test_isoforest_cic_converter_preserves_ground_truth_without_using_it(tmp_path, monkeypatch):
    class FakeIsolationForest:
        def decision_function(self, frame):
            return frame["Flow Duration"].to_numpy()

    monkeypatch.setattr(
        ds,
        "load_isoforest_bundle",
        lambda: {
            "model": FakeIsolationForest(),
            "features": ["Flow Duration"],
            "threshold": 0.1,
        },
    )
    path = tmp_path / "cic.csv"
    pd.DataFrame({
        "Label": ["BENIGN", "DDoS"],
        "Flow Duration": [-0.5, 0.0],
        "Timestamp": ["t1", "t2"],
        "Source IP": ["10.0.0.1", "10.0.0.2"],
        "Destination Port": [80, 443],
    }).to_csv(path, index=False)

    alerts = triage._convert_cic_csv(
        path,
        detector_id=ds.EXPERIMENTAL_ISOFOREST_ID,
    )

    assert len(alerts) == 1
    assert alerts.iloc[0]["event_type"] == "Suspicious Anomaly"
    assert alerts.iloc[0]["cic_original_label"] == "BENIGN"
    assert alerts.iloc[0]["detector"] == ds.EXPERIMENTAL_ISOFOREST_ID
    assert "IsolationForest anomaly score" in alerts.iloc[0]["detection_reason"]


def test_siem_generic_csv_adapter_ingests_with_provenance():
    adapter = sa.get_siem_adapter("generic_csv_siem")
    health = adapter.health_check()
    assert health["connected"] is True
    assert health["mode"] == "offline_csv"

    alerts = adapter.ingest(triage.ALERTS_FILE)
    assert len(alerts) == 20
    assert (alerts["detector"] == "generic_csv_siem").all()
    assert "detection_timestamp" in alerts.columns


def test_siem_fortisiem_stub_does_not_fake_live_connection():
    adapter = sa.get_siem_adapter("fortisiem")
    health = adapter.health_check()
    assert health["connected"] is False
    assert health["mode"] == "stub_unimplemented"
    with pytest.raises(NotImplementedError, match="not implemented"):
        adapter.ingest()


def test_unknown_siem_adapter_raises():
    with pytest.raises(ValueError, match="Unknown SIEM adapter"):
        sa.get_siem_adapter("imaginary_siem")


def test_dual_layer_bundle_loads_and_verifies_hashes_if_present():
    dual_dir = ds.TESTING_DIR / "controlled_experiment_v1" / "dual_layer_detector"
    if not (dual_dir / "layer1_anomaly_model.joblib").exists():
        pytest.skip("Optional dual-layer experiment artifact not present")
    bundle = ds.load_dual_layer_bundle()
    assert len(bundle["layer1_features"]) == 76
    assert len(bundle["layer2_features"]) == 78
    assert bundle["budget_1pct"]["layer1_threshold"] > 0.0
    if "wednesday_fpr" in bundle["budget_1pct"]:
        assert bundle["budget_1pct"]["wednesday_fpr"] <= 0.01
