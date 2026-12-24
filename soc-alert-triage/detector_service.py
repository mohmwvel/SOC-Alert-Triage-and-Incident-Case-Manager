"""Centralized detector registry, integrity checks, and alert provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from soc_health import EXPECTED_BASELINE_SHA256, file_sha256

BASE_DIR = Path(__file__).resolve().parent
TESTING_DIR = BASE_DIR / "testing-data" / "cic-ids2017"

DEFAULT_DETECTOR_ID = "live_extratrees80_baseline"
LEGACY_PRECOMPUTED_ID = "precomputed_cic_alerts_mon_wed"
EXPERIMENTAL_ISOFOREST_ID = "experimental_isoforest76_benign_only"
EXPERIMENTAL_DUAL_LAYER_ID = "experimental_dual_layer_iso76_et78"
EXPERIMENTAL_CIC_DDOS2019_ID = "experimental_cic_ddos2019_hgb_binary"
DDOS2019_DATASET_ID = "cic-ddos2019-d5224f73b59f2be7"
EXPECTED_ISOFOREST_THRESHOLD = 0.11798977241536464
EXPECTED_DDOS_MODEL_SHA256 = (
    "3540451fd460fed8687975ebebac489cb96c77806cc85c05a7965fcd459e6e01"
)
EXPECTED_DDOS_FEATURES_SHA256 = (
    "34411a1ebffd81298549bccbc1897110ece3a90c0cbea0a17983f7930f380330"
)
DDOS_EXPERIMENT_ID = (
    "cic-ddos2019-binary-dev-20261224T012830Z-a66ee56c"
)
DDOS_DECISION_THRESHOLD = 0.5
DDOS_EXTRACTED_DIR = (
    BASE_DIR / "dataset_manager_store" / "extracted" / DDOS2019_DATASET_ID
)
DDOS_ARCHIVE_MANIFEST_PATH = DDOS_EXTRACTED_DIR / "_dataset_manifest.json"
EXPECTED_DDOS_ARCHIVE_MANIFEST_SHA256 = (
    "e2dabe319ffd278f955c883849dc66a5b5461b7f87ec64850a0f6947af4454da"
)
EXPECTED_DDOS_ARCHIVE_SHA256 = (
    "d5224f73b59f2be783b620bc7046f4bf467c1fe226cfdbc036359ab40f32930d"
)

# Verified immutable SHA-256 hashes (never retrain or overwrite)
EXPECTED_HASHES = {
    "best_feature_classifier.joblib": EXPECTED_BASELINE_SHA256,
    "cic_feature_classifier.joblib": "8d3ae632442e0fa42431e31265d7de584161c8ae87bfb55dcd7b627b540c7e00",
    "isoforest_76_model.joblib": "51b37a9fc1825cecde00691b49c570aefd49cc51a335d3d1bba462ef40d9e53a",
    "isoforest_76_features.json": "2e172ceae1c93eb29012274c5ff35d665473ba859c89e38963875db97b7c3b0e",
    "layer1_anomaly_model.joblib": "8d5cfa512b6fc311376b99392887870f7e7d4f6fbb3558728b4c7511c79f1a4f",
    "raw78_binary_model.joblib": "cf5a8b230b029e0e5cf728a0e7652b9be14deb7d90d7560b8d2f0b3fd1c3c545",
    "cic_ddos2019_hgb_binary.joblib": EXPECTED_DDOS_MODEL_SHA256,
}


@dataclass(frozen=True)
class DetectorSpec:
    detector_id: str
    display_name: str
    model_version: str
    mode: str  # "baseline" | "precomputed" | "experimental"
    enabled_by_default: bool
    description: str


DETECTOR_REGISTRY: dict[str, DetectorSpec] = {
    DEFAULT_DETECTOR_ID: DetectorSpec(
        detector_id=DEFAULT_DETECTOR_ID,
        display_name="ExtraTrees-80 Baseline (Live Default)",
        model_version="best_feature_classifier.joblib@f2937578",
        mode="baseline",
        enabled_by_default=True,
        description=(
            "Immutable Mon–Tue ExtraTrees-80 multiclass baseline (78 features; "
            "classes: BENIGN, Brute Force). Used for all live CSV scoring by default."
        ),
    ),
    LEGACY_PRECOMPUTED_ID: DetectorSpec(
        detector_id=LEGACY_PRECOMPUTED_ID,
        display_name="Pre-computed CIC Alerts (Legacy Mon–Wed)",
        model_version="cic_feature_classifier.joblib@8d3ae632",
        mode="precomputed",
        enabled_by_default=False,
        description=(
            "Static pre-generated cic_ids2017_alerts.csv produced offline by the older "
            "Mon–Wed 4-class model. Not used for live CSV uploads."
        ),
    ),
    EXPERIMENTAL_DUAL_LAYER_ID: DetectorSpec(
        detector_id=EXPERIMENTAL_DUAL_LAYER_ID,
        display_name="Dual-Layer IsoForest-76 + ExtraTrees-78 (Experimental)",
        model_version="dual_layer@iso8d5cfa51+etcf5a8b23",
        mode="experimental",
        enabled_by_default=False,
        description=(
            "Optional experimental OR-fusion detector (Layer 1 benign-only IsolationForest "
            "on 76 port-free features + Layer 2 ExtraTrees-80 binary on 78 features). "
            "Disabled by default; thresholds calibrated on overlap-free Wednesday only."
        ),
    ),
    EXPERIMENTAL_CIC_DDOS2019_ID: DetectorSpec(
        detector_id=EXPERIMENTAL_CIC_DDOS2019_ID,
        display_name="CIC-DDoS2019 (Development Model)",
        model_version=f"cic-ddos2019-hgb78@{EXPECTED_DDOS_MODEL_SHA256[:8]}",
        mode="experimental",
        enabled_by_default=False,
        description=(
            "Binary BENIGN/MALICIOUS CIC-DDoS2019 development model. "
            "Validation reused a previously evaluated test-only partition; "
            "not independent generalization evidence."
        ),
    ),
    EXPERIMENTAL_ISOFOREST_ID: DetectorSpec(
        detector_id=EXPERIMENTAL_ISOFOREST_ID,
        display_name="IsolationForest-76 Benign-Only (Experimental)",
        model_version="isoforest76@51b37a9f",
        mode="experimental",
        enabled_by_default=False,
        description=(
            "Benign-only IsolationForest on 76 CIC flow features, selected using "
            "overlap-free Wednesday validation; not evaluated or activated as production."
        ),
    ),
}


def list_detectors(*, include_experimental: bool = False) -> list[DetectorSpec]:
    items = [DETECTOR_REGISTRY[DEFAULT_DETECTOR_ID]]
    if include_experimental:
        items.extend((
            DETECTOR_REGISTRY[EXPERIMENTAL_ISOFOREST_ID],
            DETECTOR_REGISTRY[EXPERIMENTAL_DUAL_LAYER_ID],
            DETECTOR_REGISTRY[EXPERIMENTAL_CIC_DDOS2019_ID],
        ))
    return items


def get_detector_spec(detector_id: str) -> DetectorSpec:
    if detector_id not in DETECTOR_REGISTRY:
        raise ValueError(f"Unknown detector_id: {detector_id}")
    return DETECTOR_REGISTRY[detector_id]


def _verify_file_hash(path: Path, expected_sha256: str) -> str:
    if not path.exists():
        raise ValueError(f"Required model artifact missing: {path}")
    actual = file_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"Model integrity check failed for {path.name}: "
            f"expected {expected_sha256[:12]}..., got {actual[:12]}..."
        )
    return actual


def _read_ddos2019_source_manifest() -> dict[str, dict]:
    """Read the pinned extraction manifest without opening any dataset CSV rows."""
    _verify_file_hash(
        DDOS_ARCHIVE_MANIFEST_PATH,
        EXPECTED_DDOS_ARCHIVE_MANIFEST_SHA256,
    )
    try:
        manifest = json.loads(DDOS_ARCHIVE_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Cannot read the CIC-DDoS2019 source manifest: {err}") from err
    if (
        not isinstance(manifest, dict)
        or manifest.get("dataset_id") != DDOS2019_DATASET_ID
        or manifest.get("source_id") != "cic-ddos2019"
        or manifest.get("archive_sha256") != EXPECTED_DDOS_ARCHIVE_SHA256
        or not isinstance(manifest.get("files"), list)
    ):
        raise ValueError("CIC-DDoS2019 extraction manifest does not match the pinned dataset")

    entries = {}
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError("CIC-DDoS2019 extraction manifest has an invalid file entry")
        name = entry.get("relative_name")
        digest = entry.get("sha256")
        byte_size = entry.get("byte_size")
        relative = PurePosixPath(name) if isinstance(name, str) else None
        if (
            relative is None
            or relative.is_absolute()
            or relative.as_posix() != name
            or any(part in {"", ".", ".."} or ":" in part for part in relative.parts)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
            or not isinstance(byte_size, int)
            or byte_size < 0
            or entry.get("role") != "test"
            or name in entries
        ):
            raise ValueError("CIC-DDoS2019 extraction manifest has invalid CSV metadata")
        entries[name] = {
            "sha256": digest.lower(),
            "byte_size": byte_size,
        }
    if not entries:
        raise ValueError("CIC-DDoS2019 extraction manifest contains no CSVs")
    return entries


def list_ddos2019_source_files() -> list[str]:
    """List registered CIC-DDoS2019 files after validating the small manifest."""
    return sorted(_read_ddos2019_source_manifest())


def verify_ddos2019_source_file(relative_name: str) -> Path:
    """Verify one registered CSV against its pinned extraction manifest before use."""
    entries = _read_ddos2019_source_manifest()
    if relative_name not in entries:
        raise ValueError(f"Unregistered CIC-DDoS2019 CSV: {relative_name}")
    relative = PurePosixPath(relative_name)
    root = DDOS_EXTRACTED_DIR.resolve()
    path = root.joinpath(*relative.parts).resolve()
    try:
        path.relative_to(root)
    except ValueError as err:
        raise ValueError("CIC-DDoS2019 CSV path escapes its registered extraction") from err
    entry = entries[relative_name]
    if not path.is_file():
        raise ValueError(f"Registered CIC-DDoS2019 CSV is missing: {relative_name}")
    if path.stat().st_size != entry["byte_size"]:
        raise ValueError(f"Registered CIC-DDoS2019 CSV size mismatch: {relative_name}")
    actual = file_sha256(path)
    if actual.lower() != entry["sha256"]:
        raise ValueError(f"Registered CIC-DDoS2019 CSV SHA-256 mismatch: {relative_name}")
    return path


def load_isoforest_bundle() -> dict:
    """Load the locked, validation-selected 76-feature IsolationForest candidate."""
    from joblib import load

    experiment_dir = TESTING_DIR / "controlled_experiment_v1" / "p1_ablations"
    model_path = experiment_dir / "isoforest_76_benign_only" / "model.joblib"
    features_path = experiment_dir / "isoforest_76_benign_only" / "feature_columns.json"
    lock_path = experiment_dir / "locked_config.json"

    if not lock_path.exists():
        raise ValueError(
            "The experimental IsolationForest is not available. "
            "Run controlled_experiment_v1/run_p1_ablations.py first."
        )
    try:
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Cannot read the IsolationForest experiment lock: {err}") from err
    if (
        locked.get("experiment_id") != "p1_selected_winner"
        or locked.get("candidate") != "isoforest_76_benign_only"
        or locked.get("baseline_model_sha256") != EXPECTED_BASELINE_SHA256
    ):
        raise ValueError("IsolationForest experiment lock does not match the verified candidate.")

    _verify_file_hash(
        BASE_DIR / "testing-data" / "cic-ids2017" / "best_feature_classifier.joblib",
        EXPECTED_BASELINE_SHA256,
    )
    _verify_file_hash(model_path, EXPECTED_HASHES["isoforest_76_model.joblib"])
    _verify_file_hash(features_path, EXPECTED_HASHES["isoforest_76_features.json"])
    if locked.get("model_sha256") != EXPECTED_HASHES["isoforest_76_model.joblib"]:
        raise ValueError("Locked IsolationForest model hash does not match the verified candidate.")
    if locked.get("feature_columns_sha256") != EXPECTED_HASHES["isoforest_76_features.json"]:
        raise ValueError("Locked IsolationForest feature hash does not match the verified schema.")

    features = json.loads(features_path.read_text(encoding="utf-8"))
    baseline_features_path = TESTING_DIR / "best_feature_columns.json"
    baseline_features = json.loads(baseline_features_path.read_text(encoding="utf-8"))
    expected_features = [
        name for name in baseline_features
        if name not in ("Destination Port", "Fwd Header Length.1")
    ]
    if len(features) != 76 or features != expected_features:
        raise ValueError("IsolationForest feature schema does not match the 76-feature experiment.")

    threshold = float(locked.get("primary_threshold_fpr_le_1pct"))
    if not np.isfinite(threshold) or threshold != EXPECTED_ISOFOREST_THRESHOLD:
        raise ValueError("IsolationForest threshold does not match its locked Wednesday calibration.")

    return {
        "model": load(model_path),
        "features": features,
        "threshold": threshold,
    }


def score_cic_chunk_isoforest(chunk: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score one CIC CSV chunk with the optional locked IsolationForest candidate."""
    features = chunk.reindex(columns=bundle["features"]).apply(
        pd.to_numeric, errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))
    scores = -bundle["model"].decision_function(features)
    threshold = float(bundle["threshold"])
    flagged = scores >= threshold
    reason = f"IsolationForest anomaly score >= Wednesday threshold {threshold:.6f}"
    return pd.DataFrame({
        "flagged": flagged,
        "event_type": np.where(flagged, "Suspicious Anomaly", "BENIGN"),
        "detection_score": scores,
        "threshold_used": f"{threshold:.6f} (Wednesday FPR <= 1%)",
        "detection_reason": np.where(flagged, reason, ""),
    }, index=chunk.index)


def load_dual_layer_bundle() -> dict:
    """Verify SHA-256 integrity, schemas, and Wednesday-calibrated thresholds before loading."""
    from joblib import load

    dual_dir = TESTING_DIR / "controlled_experiment_v1" / "dual_layer_detector"
    raw78_dir = TESTING_DIR / "controlled_experiment_v1" / "raw78_binary_control"

    l1_model_path = dual_dir / "layer1_anomaly_model.joblib"
    l1_feat_path = dual_dir / "layer1_features.json"
    l2_model_path = raw78_dir / "model.joblib"
    l2_feat_path = raw78_dir / "feature_columns.json"
    cal_path = dual_dir / "calibrated_thresholds.json"
    val_report_path = dual_dir / "validation_report.json"

    _verify_file_hash(l1_model_path, EXPECTED_HASHES["layer1_anomaly_model.joblib"])
    _verify_file_hash(l2_model_path, EXPECTED_HASHES["raw78_binary_model.joblib"])

    l1_features = json.loads(l1_feat_path.read_text(encoding="utf-8"))
    l2_features = json.loads(l2_feat_path.read_text(encoding="utf-8"))
    if len(l1_features) != 76 or len(l2_features) != 78:
        raise ValueError(
            f"Unexpected dual-layer feature schema: L1={len(l1_features)}, L2={len(l2_features)}"
        )

    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        budget_1 = cal["budget_1pct"]
        budget_5 = cal["budget_5pct"]
    elif val_report_path.exists():
        vr = json.loads(val_report_path.read_text(encoding="utf-8"))
        b1 = vr["validation_fusion_1pct_budget"]
        b5 = vr["validation_fusion_5pct_budget"]
        budget_1 = {
            "layer1_threshold": float(b1["layer1_threshold"]),
            "layer2_threshold": float(b1["layer2_threshold"]),
            "wednesday_fpr": float(b1["combined_metrics"]["false_positive_rate"]),
        }
        budget_5 = {
            "layer1_threshold": float(b5["layer1_threshold"]),
            "layer2_threshold": float(b5["layer2_threshold"]),
            "wednesday_fpr": float(b5["combined_metrics"]["false_positive_rate"]),
        }
    else:
        raise ValueError("Missing Wednesday calibration file for dual-layer detector.")

    return {
        "layer1_model": load(l1_model_path),
        "layer1_features": l1_features,
        "layer2_model": load(l2_model_path),
        "layer2_features": l2_features,
        "budget_1pct": budget_1,
        "budget_5pct": budget_5,
    }


def load_ddos2019_binary_bundle() -> dict:
    """Verify and load the saved, experimental CIC-DDoS2019 binary detector."""
    from joblib import load
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    experiment_dir = (
        BASE_DIR / "dataset_manager_store" / "experimental_binary_runs"
        / DDOS_EXPERIMENT_ID
    )
    model_path = experiment_dir / "model.joblib"
    configuration_path = experiment_dir / "configuration.json"
    features_path = experiment_dir / "feature_columns.json"
    baseline_features_path = TESTING_DIR / "best_feature_columns.json"

    try:
        configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
        features = json.loads(features_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Cannot read the CIC-DDoS2019 model contract: {err}") from err
    if not isinstance(configuration, dict):
        raise ValueError("CIC-DDoS2019 experiment configuration must be a JSON object")

    _verify_file_hash(model_path, EXPECTED_DDOS_MODEL_SHA256)
    _verify_file_hash(baseline_features_path, EXPECTED_DDOS_FEATURES_SHA256)
    try:
        baseline_features = json.loads(baseline_features_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(f"Cannot read the pinned 78-feature contract: {err}") from err

    try:
        configured_threshold = float(configuration.get("decision_threshold", -1.0))
    except (TypeError, ValueError) as err:
        raise ValueError("CIC-DDoS2019 decision threshold is invalid") from err
    candidate_parameters = configuration.get("candidate_parameters", {})
    if not isinstance(candidate_parameters, dict):
        raise ValueError("CIC-DDoS2019 candidate configuration must be a JSON object")
    configured_model_hash = configuration.get("model_sha256")
    configured_feature_hash = configuration.get("feature_columns_sha256")
    if (
        configuration.get("experiment_id") != DDOS_EXPERIMENT_ID
        or configuration.get("dataset_id") != DDOS2019_DATASET_ID
        or configuration.get("status") != "development_validation_only"
        or configuration.get("independent_test") is not False
        or configuration.get("registered_dataset_role") != "test"
        or configuration.get("prior_external_evaluation_partition") is not True
        or not isinstance(configured_model_hash, str)
        or configured_model_hash.lower() != EXPECTED_DDOS_MODEL_SHA256
        or configuration.get("feature_count") != 78
        or not isinstance(configured_feature_hash, str)
        or configured_feature_hash.lower() != EXPECTED_DDOS_FEATURES_SHA256
        or configured_threshold != DDOS_DECISION_THRESHOLD
        or configuration.get("selection_rule")
        != "highest validation F1, then average precision, then model name"
        or candidate_parameters.get("HistGradientBoosting") is None
    ):
        raise ValueError("CIC-DDoS2019 experiment configuration does not match its saved lock")
    if (
        not isinstance(features, list)
        or len(features) != 78
        or any(not isinstance(feature, str) or not feature for feature in features)
        or len(set(features)) != 78
        or features != baseline_features
    ):
        raise ValueError(
            "CIC-DDoS2019 saved feature order is incompatible with the pinned 78-feature contract"
        )

    model = load(model_path)
    if (
        not isinstance(model, Pipeline)
        or not isinstance(model.named_steps.get("imputer"), SimpleImputer)
        or model.named_steps["imputer"].strategy != "median"
        or not isinstance(
            model.named_steps.get("classifier"),
            HistGradientBoostingClassifier,
        )
        or list(map(str, model.classes_)) != ["BENIGN", "MALICIOUS"]
        or int(model.n_features_in_) != 78
        or len(model.named_steps["imputer"].statistics_) != 78
    ):
        raise ValueError(
            "Saved CIC-DDoS2019 artifact is not the expected median-imputed "
            "78-feature HistGradientBoosting binary pipeline"
        )

    return {
        "model": model,
        "features": features,
        "threshold": DDOS_DECISION_THRESHOLD,
        "classes": list(map(str, model.classes_)),
    }


def score_cic_ddos2019_chunk(chunk: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score one CIC-DDoS2019 chunk without consulting its optional Label column."""
    features = list(bundle["features"])
    missing = [feature for feature in features if feature not in chunk.columns]
    if missing:
        raise ValueError(
            "CIC-DDoS2019 chunk is missing required model features: "
            + ", ".join(missing)
        )

    numeric = chunk.loc[:, features].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([float("inf"), float("-inf")], float("nan"))
    valid_rows = numeric.notna().any(axis=1)
    scores = pd.Series(float("nan"), index=chunk.index, dtype=float)
    if valid_rows.any():
        classes = list(map(str, bundle["model"].classes_))
        if set(classes) != {"BENIGN", "MALICIOUS"}:
            raise ValueError("CIC-DDoS2019 model classes must be BENIGN and MALICIOUS")
        malicious_index = classes.index("MALICIOUS")
        probabilities = bundle["model"].predict_proba(
            numeric.loc[valid_rows].to_numpy(dtype=float)
        )
        if (
            probabilities.ndim != 2
            or probabilities.shape != (int(valid_rows.sum()), len(classes))
            or not np.isfinite(probabilities).all()
        ):
            raise ValueError("CIC-DDoS2019 model returned invalid class probabilities")
        scores.loc[valid_rows] = probabilities[:, malicious_index]

    threshold = float(bundle["threshold"])
    flagged = scores.ge(threshold).fillna(False)
    return pd.DataFrame({
        "flagged": flagged,
        "valid_features": valid_rows,
        "event_type": np.where(flagged, "DDoS", "BENIGN"),
        "detection_score": scores,
        "threshold_used": f"{threshold:.6f}",
    }, index=chunk.index)


def score_cic_chunk_dual_layer(
    chunk: pd.DataFrame,
    bundle: dict,
    *,
    budget: str = "1pct",
) -> pd.DataFrame:
    """Score one CIC-IDS2017 chunk with the optional experimental dual-layer detector."""
    if budget not in ("1pct", "5pct"):
        raise ValueError(f"Unsupported dual-layer FPR budget: {budget}")

    params = bundle["budget_1pct"] if budget == "1pct" else bundle["budget_5pct"]
    l1_thr = float(params["layer1_threshold"])
    l2_thr = float(params["layer2_threshold"])

    x_l1 = chunk.reindex(columns=bundle["layer1_features"]).apply(
        pd.to_numeric, errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))
    x_l2 = chunk.reindex(columns=bundle["layer2_features"]).apply(
        pd.to_numeric, errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))

    l1_scores = -bundle["layer1_model"].decision_function(x_l1)
    l2_model = bundle["layer2_model"]
    mal_idx = list(l2_model.classes_).index("MALICIOUS")
    l2_scores = l2_model.predict_proba(x_l2)[:, mal_idx]

    l1_flag = l1_scores >= l1_thr
    l2_flag = l2_scores >= l2_thr
    flagged = l1_flag | l2_flag

    reasons = []
    for f1, f2 in zip(l1_flag, l2_flag):
        if f1 and f2:
            reasons.append("Anomaly (L1) + Known Pattern (L2)")
        elif f1:
            reasons.append("Anomaly outlier vs BENIGN baseline (L1)")
        elif f2:
            reasons.append("Supervised Brute-Force-adjacent pattern (L2)")
        else:
            reasons.append("")

    # Use normalized max excess ratio as unified numeric score for triage display
    return pd.DataFrame({
        "flagged": flagged,
        "event_type": np.where(flagged, "Suspicious Anomaly", "BENIGN"),
        "detection_score": np.maximum(
            l1_scores - l1_thr,
            l2_scores - l2_thr,
        ),
        "layer1_score": l1_scores,
        "layer2_score": l2_scores,
        "threshold_used": f"L1>={l1_thr:.4f}|L2>={l2_thr:.4f} ({budget})",
        "detection_reason": reasons,
    }, index=chunk.index)


def attach_provenance(
    df: pd.DataFrame,
    *,
    detector_id: str,
    model_version: str,
    score_col: str | None = None,
    threshold_value: str = "model_default",
    reason_value: str = "Detector prediction",
) -> pd.DataFrame:
    """Ensure every alert carries uniform provenance metadata."""
    out = df.copy()
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if "detector" not in out.columns:
        out["detector"] = detector_id
    if "model_version" not in out.columns:
        out["model_version"] = model_version
    if "detection_score" not in out.columns:
        out["detection_score"] = (
            out[score_col] if score_col and score_col in out.columns else "N/A"
        )
    if "detection_threshold" not in out.columns:
        out["detection_threshold"] = threshold_value
    if "detection_timestamp" not in out.columns:
        out["detection_timestamp"] = now_utc
    if "detection_reason" not in out.columns:
        out["detection_reason"] = reason_value
    return out
