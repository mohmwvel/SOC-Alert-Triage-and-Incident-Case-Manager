"""Tests for explicit CIC-IDS2017 and CIC-DDoS2019 detector routing."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import detector_service as ds  # noqa: E402
import triage  # noqa: E402


class FakeBinaryPipeline:
    classes_ = np.array(["MALICIOUS", "BENIGN"])

    def predict_proba(self, features):
        flow_duration_index = _features().index("Flow Duration")
        malicious = features[:, flow_duration_index].astype(float) > 1.5
        return np.column_stack((np.where(malicious, 0.8, 0.2), np.where(malicious, 0.2, 0.8)))


def _features() -> list[str]:
    return json.loads(
        (ds.TESTING_DIR / "best_feature_columns.json").read_text(encoding="utf-8")
    )


def _fake_bundle() -> dict:
    return {
        "model": FakeBinaryPipeline(),
        "features": _features(),
        "threshold": 0.5,
        "classes": ["MALICIOUS", "BENIGN"],
    }


def _write_ddos_csv(
    path: Path,
    *,
    omit: str | None = None,
    include_label: bool = True,
) -> Path:
    features = [feature for feature in _features() if feature != omit]
    metadata_columns = ["Timestamp", "Source IP"]
    if include_label:
        metadata_columns.append("Label")
    columns = features + metadata_columns
    rows = []
    for duration, label, ip in (
        ("1", "DrDoS_DNS", "192.0.2.1"),
        ("2", "BENIGN", "192.0.2.2"),
        ("3", "DrDoS_UDP", "192.0.2.3"),
    ):
        row = {feature: "1" for feature in features}
        row["Flow Duration"] = duration
        row["Destination Port"] = "443"
        row.update({"Timestamp": "2019-01-12 00:00:00", "Source IP": ip})
        if include_label:
            row["Label"] = label
        rows.append(row)
    pd.DataFrame(rows, columns=columns[::-1]).to_csv(path, index=False)
    return path


def test_default_detector_remains_cic_ids2017_baseline():
    assert ds.list_detectors() == [ds.get_detector_spec(ds.DEFAULT_DETECTOR_ID)]
    assert ds.get_detector_spec(ds.DEFAULT_DETECTOR_ID).enabled_by_default is True
    ddos_spec = ds.get_detector_spec(ds.EXPERIMENTAL_CIC_DDOS2019_ID)
    assert ddos_spec.enabled_by_default is False
    assert ddos_spec.mode == "experimental"
    assert ds.EXPERIMENTAL_CIC_DDOS2019_ID in {
        detector.detector_id for detector in ds.list_detectors(include_experimental=True)
    }


def test_ddos_chunk_scoring_uses_malicious_class_index_and_ignores_label():
    features = _features()
    rows = []
    for duration, label in (("1", "DrDoS_DNS"), ("2", "BENIGN")):
        row = {feature: "1" for feature in features}
        row["Flow Duration"] = duration
        row["Label"] = label
        rows.append(row)
    chunk = pd.DataFrame(rows)

    scores = ds.score_cic_ddos2019_chunk(chunk, _fake_bundle())
    changed_labels = chunk.assign(Label=["BENIGN", "DrDoS_UDP"])
    changed_scores = ds.score_cic_ddos2019_chunk(changed_labels, _fake_bundle())

    assert scores["flagged"].tolist() == [False, True]
    assert scores["detection_score"].tolist() == [0.2, 0.8]
    assert scores["event_type"].tolist() == ["BENIGN", "DDoS"]
    pd.testing.assert_series_equal(scores["flagged"], changed_scores["flagged"])


def test_ddos_chunk_scoring_rejects_missing_features_and_skips_empty_rows():
    bundle = _fake_bundle()
    with pytest.raises(ValueError, match="missing required model features"):
        ds.score_cic_ddos2019_chunk(pd.DataFrame({"Label": ["DDoS"]}), bundle)

    chunk = pd.DataFrame([{feature: "" for feature in bundle["features"]}])
    scores = ds.score_cic_ddos2019_chunk(chunk, bundle)
    assert scores["valid_features"].tolist() == [False]
    assert scores["flagged"].tolist() == [False]
    assert scores["detection_score"].isna().all()


def test_ddos_csv_routes_to_experimental_detector_with_stable_unique_alert_ids(
    tmp_path, monkeypatch
):
    source = _write_ddos_csv(tmp_path / "ddos.csv", include_label=False)
    monkeypatch.setattr(ds, "load_ddos2019_binary_bundle", _fake_bundle)
    convert = triage._convert_cic_ddos2019_csv
    monkeypatch.setattr(
        triage,
        "_convert_cic_ddos2019_csv",
        lambda path: convert(path, chunk_size=1),
    )

    first = triage.load_alerts(
        source,
        detector_id=ds.EXPERIMENTAL_CIC_DDOS2019_ID,
        dataset_id=ds.DDOS2019_DATASET_ID,
    )
    second = triage.load_alerts(
        source,
        detector_id=ds.EXPERIMENTAL_CIC_DDOS2019_ID,
        dataset_id=ds.DDOS2019_DATASET_ID,
    )

    assert len(first) == 2
    assert first["event_type"].tolist() == ["DDoS", "DDoS"]
    assert first["cic_original_label"].tolist() == ["", ""]
    assert first["detector"].tolist() == [
        ds.EXPERIMENTAL_CIC_DDOS2019_ID,
        ds.EXPERIMENTAL_CIC_DDOS2019_ID,
    ]
    assert first["alert_id"].is_unique
    assert first["alert_id"].tolist() == [
        "DD19-000000000001",
        "DD19-000000000002",
    ]
    assert first["alert_id"].tolist() == second["alert_id"].tolist()
    assert "not an attack-family classification" in first.iloc[0]["detection_reason"]


def test_ddos_routing_rejects_wrong_detector_and_incompatible_schema(tmp_path, monkeypatch):
    source = _write_ddos_csv(tmp_path / "ddos.csv")
    monkeypatch.setattr(ds, "load_ddos2019_binary_bundle", _fake_bundle)

    with pytest.raises(ValueError, match="requires its registered experimental binary detector"):
        triage.load_alerts(
            source,
            detector_id=ds.DEFAULT_DETECTOR_ID,
            dataset_id=ds.DDOS2019_DATASET_ID,
        )

    missing_feature = _write_ddos_csv(tmp_path / "missing.csv", omit="Flow Duration")
    with pytest.raises(ValueError, match="missing: Flow Duration"):
        triage.load_alerts(
            missing_feature,
            detector_id=ds.EXPERIMENTAL_CIC_DDOS2019_ID,
            dataset_id=ds.DDOS2019_DATASET_ID,
        )

    with pytest.raises(ValueError, match="requires explicit CIC-DDoS2019 dataset routing"):
        triage.load_alerts(
            source,
            detector_id=ds.EXPERIMENTAL_CIC_DDOS2019_ID,
        )


def test_ddos_all_invalid_rows_produce_empty_alert_set(tmp_path, monkeypatch):
    features = _features()
    source = tmp_path / "empty-alerts.csv"
    pd.DataFrame([{feature: "" for feature in features}]).to_csv(source, index=False)
    monkeypatch.setattr(ds, "load_ddos2019_binary_bundle", _fake_bundle)

    alerts = triage.load_alerts(
        source,
        detector_id=ds.EXPERIMENTAL_CIC_DDOS2019_ID,
        dataset_id=ds.DDOS2019_DATASET_ID,
    )

    assert alerts.empty
    assert set(triage.REQUIRED_COLUMNS).issubset(alerts.columns)


def test_cic_ids2017_route_stays_on_its_selected_detector(tmp_path, monkeypatch):
    source = tmp_path / "ids.csv"
    source.write_text("Label\nBENIGN\n", encoding="utf-8")
    calls = []

    def fake_cic_converter(path, detector_id=None, dual_layer_budget="1pct"):
        calls.append(detector_id)
        return pd.DataFrame([{
            "alert_id": "CIC-00000001",
            "timestamp": "2026-12-24 00:00:00",
            "source": "CIC-IDS2017",
            "username": "unknown",
            "host": "Port 443",
            "source_ip": "unknown",
            "event_type": "DDoS",
            "description": "CIC-IDS2017 baseline prediction",
            "severity_hint": "high",
        }])

    monkeypatch.setattr(triage, "_convert_cic_csv", fake_cic_converter)
    alerts = triage.load_alerts(
        source,
        detector_id=ds.DEFAULT_DETECTOR_ID,
        dataset_id="cic-ids2017",
    )

    assert calls == [ds.DEFAULT_DETECTOR_ID]
    assert alerts.iloc[0]["source"] == "CIC-IDS2017"


def test_saved_ddos_artifact_is_pinned_and_compatible():
    model_path = (
        APP_DIR / "dataset_manager_store" / "experimental_binary_runs"
        / ds.DDOS_EXPERIMENT_ID / "model.joblib"
    )
    if not model_path.is_file():
        pytest.skip("Saved experimental CIC-DDoS2019 artifact is not present")

    bundle = ds.load_ddos2019_binary_bundle()
    assert bundle["features"] == _features()
    assert bundle["threshold"] == 0.5
    assert bundle["classes"] == ["BENIGN", "MALICIOUS"]

    row = {feature: "1" for feature in bundle["features"]}
    row["Flow Duration"] = "1"
    prediction = ds.score_cic_ddos2019_chunk(pd.DataFrame([row]), bundle)
    assert prediction["valid_features"].tolist() == [True]
    assert prediction["event_type"].tolist()[0] in ("BENIGN", "DDoS")


def test_modified_ddos_model_hash_aborts_loading(monkeypatch):
    model_path = (
        APP_DIR / "dataset_manager_store" / "experimental_binary_runs"
        / ds.DDOS_EXPERIMENT_ID / "model.joblib"
    )
    if not model_path.is_file():
        pytest.skip("Saved experimental CIC-DDoS2019 artifact is not present")

    monkeypatch.setattr(ds, "EXPECTED_DDOS_MODEL_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="Model integrity check failed"):
        ds.load_ddos2019_binary_bundle()


def _write_source_manifest(tmp_path, monkeypatch):
    extracted = tmp_path / "extracted"
    csv_path = extracted / "01-12" / "sample.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_bytes(b"synthetic source file")
    manifest_path = extracted / "_dataset_manifest.json"
    manifest = {
        "dataset_id": ds.DDOS2019_DATASET_ID,
        "source_id": "cic-ddos2019",
        "archive_sha256": ds.EXPECTED_DDOS_ARCHIVE_SHA256,
        "files": [{
            "relative_name": "01-12/sample.csv",
            "byte_size": csv_path.stat().st_size,
            "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "role": "test",
        }],
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    monkeypatch.setattr(ds, "DDOS_EXTRACTED_DIR", extracted)
    monkeypatch.setattr(ds, "DDOS_ARCHIVE_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(
        ds,
        "EXPECTED_DDOS_ARCHIVE_MANIFEST_SHA256",
        hashlib.sha256(manifest_bytes).hexdigest(),
    )
    return csv_path, manifest_path


def test_registered_ddos_source_file_is_listed_and_hash_verified(tmp_path, monkeypatch):
    csv_path, _ = _write_source_manifest(tmp_path, monkeypatch)

    assert ds.list_ddos2019_source_files() == ["01-12/sample.csv"]
    assert ds.verify_ddos2019_source_file("01-12/sample.csv") == csv_path
    with pytest.raises(ValueError, match="Unregistered CIC-DDoS2019 CSV"):
        ds.verify_ddos2019_source_file("../outside.csv")


def test_registered_ddos_source_file_rejects_modified_and_missing_files(
    tmp_path, monkeypatch
):
    csv_path, _ = _write_source_manifest(tmp_path, monkeypatch)
    csv_path.write_bytes(b"modified source file")
    with pytest.raises(ValueError, match="size mismatch|SHA-256 mismatch"):
        ds.verify_ddos2019_source_file("01-12/sample.csv")

    csv_path.unlink()
    with pytest.raises(ValueError, match="is missing"):
        ds.verify_ddos2019_source_file("01-12/sample.csv")
