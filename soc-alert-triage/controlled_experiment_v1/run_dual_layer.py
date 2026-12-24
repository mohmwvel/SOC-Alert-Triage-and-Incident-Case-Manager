"""Isolated Dual-Layer SOC Detector Experiment (no live model replacement).

Architecture (zero supervised stacking leakage):
  - Layer 1 (Zero-Shot Anomaly Gate): IsolationForest trained ONLY on Mon-Tue
    BENIGN flows (76 port-free features), comparing raw median-imputed vs
    log1p-stabilized + RobustScaler preprocessing on natural Wednesday validation.
  - Layer 2 (Known-Pattern Classifier): ExtraTrees-80 binary trained on Mon-Tue
    (60k stratified BENIGN + all unique Brute Force, 78 features).
  - Transparent OR Fusion Policy: Flag alert if Layer 1 OR Layer 2 exceeds its
    independent Wednesday-calibrated threshold.
      * Combined FPR <= 1% budget: each layer tuned to Wed FPR <= 0.5%
      * Combined FPR <= 5% budget: each layer tuned to Wed FPR <= 2.5%

Notice: Thursday-Friday is NOT touched during fitting or threshold selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(APP_DIR))

from controlled_experiment_v1.run_raw78_control import (  # noqa: E402
    BASELINE_FEATURES_PATH,
    BASELINE_MODEL_PATH,
    DEFAULT_BENIGN_PER_DAY,
    DEFAULT_SEED,
    EXPECTED_BASELINE_SHA256,
    ORIGINAL_DIR,
    TRAIN_FILES,
    VALIDATION_FILES,
    assert_not_protected_test_file,
    compute_binary_metrics,
    file_sha256,
    git_commit_sha,
    load_feature_columns,
    per_raw_label_breakdown,
    prepare_splits,
)

DATA_DIR = APP_DIR / "testing-data" / "cic-ids2017"
P0_MODEL_PATH = DATA_DIR / "controlled_experiment_v1" / "raw78_binary_control" / "model.joblib"
P1_ISO76_PATH = DATA_DIR / "controlled_experiment_v1" / "p1_ablations" / "isoforest_76_benign_only" / "model.joblib"
DEFAULT_OUTPUT_DIR = DATA_DIR / "controlled_experiment_v1" / "dual_layer_detector"
DROP_FOR_76 = ("Destination Port", "Fwd Header Length.1")


def signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Stabilize heavy-tailed CIC flow rates/durations while preserving sign."""
    return np.sign(arr) * np.log1p(np.abs(arr))


def pick_threshold_at_fpr(
    scores: np.ndarray,
    val_y: np.ndarray,
    max_fpr: float,
) -> float:
    """Select smallest threshold guaranteeing strict FPR <= max_fpr on benign rows.

    Handles score ties conservatively so the empirical fraction of benign scores
    ``>= threshold`` never exceeds ``max_fpr``.
    """
    benign_scores = np.sort(scores[val_y == "BENIGN"])
    n_benign = benign_scores.size
    if n_benign == 0:
        raise RuntimeError("No benign rows available for FPR calibration")
    max_fp = int(np.floor(max_fpr * n_benign))
    if max_fp <= 0:
        return float(np.nextafter(benign_scores[-1], np.inf))
    # Index where remaining tail (including ties) has at most max_fp elements
    start_idx = n_benign - max_fp
    candidate = benign_scores[start_idx]
    # Walk right past any tie block whose inclusion would push FP count > max_fp
    first_of_tie = int(np.searchsorted(benign_scores, candidate, side="left"))
    if n_benign - first_of_tie <= max_fp:
        return float(candidate)
    after_tie = int(np.searchsorted(benign_scores, candidate, side="right"))
    if after_tie >= n_benign:
        return float(np.nextafter(benign_scores[-1], np.inf))
    return float(benign_scores[after_tie])


def fuse_or_policy(
    layer1_scores: np.ndarray,
    layer1_threshold: float,
    layer2_scores: np.ndarray,
    layer2_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fused_alert, layer1_alert, layer2_alert) boolean arrays."""
    l1 = layer1_scores >= layer1_threshold
    l2 = layer2_scores >= layer2_threshold
    return (l1 | l2), l1, l2


def evaluate_fusion_split(
    name: str,
    y_binary: np.ndarray,
    raw_labels: np.ndarray,
    l1_scores: np.ndarray,
    l1_thr: float,
    l2_scores: np.ndarray,
    l2_thr: float,
) -> dict:
    fused, l1_flag, l2_flag = fuse_or_policy(l1_scores, l1_thr, l2_scores, l2_thr)
    actual_mal = y_binary == "MALICIOUS"
    return {
        "policy": name,
        "layer1_threshold": float(l1_thr),
        "layer2_threshold": float(l2_thr),
        "combined_metrics": compute_binary_metrics(actual_mal, fused),
        "layer1_only_metrics": compute_binary_metrics(actual_mal, l1_flag),
        "layer2_only_metrics": compute_binary_metrics(actual_mal, l2_flag),
        "overlap_flagged_both": int((l1_flag & l2_flag).sum()),
        "confusion_matrix": confusion_matrix(
            y_binary,
            np.where(fused, "MALICIOUS", "BENIGN"),
            labels=["BENIGN", "MALICIOUS"],
        ).tolist(),
        "per_raw_label": per_raw_label_breakdown(raw_labels, fused),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign-per-day", type=int, default=DEFAULT_BENIGN_PER_DAY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    pre_sha = file_sha256(BASELINE_MODEL_PATH)
    if pre_sha != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(f"Baseline SHA mismatch before dual-layer run: {pre_sha}")

    for name in TRAIN_FILES + VALIDATION_FILES:
        assert_not_protected_test_file(name)

    base_cols = load_feature_columns(BASELINE_FEATURES_PATH)
    keep_idx = [i for i, c in enumerate(base_cols) if c not in DROP_FOR_76]
    cols_76 = [base_cols[i] for i in keep_idx]

    data = prepare_splits(
        train_paths=[ORIGINAL_DIR / n for n in TRAIN_FILES],
        validation_paths=[ORIGINAL_DIR / n for n in VALIDATION_FILES],
        feature_columns=base_cols,
        benign_per_day=args.benign_per_day,
        random_state=args.seed,
    )
    train_x, train_y = data["train_x"], data["train_y"]
    val_x, val_y, val_raw = data["val_x"], data["val_y"], data["val_raw_labels"]
    benign_mask = train_y == "BENIGN"

    # Compare raw 76-feature IsoForest (P1) vs signed-log1p + RobustScaler IsoForest
    l1_raw_model = load(P1_ISO76_PATH)
    l1_raw_scores = -l1_raw_model.decision_function(val_x[:, keep_idx])

    l1_scaled_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("classifier", IsolationForest(
            n_estimators=200,
            max_samples=4096,
            contamination="auto",
            random_state=args.seed,
            n_jobs=-1,
        )),
    ])
    train_76_log = signed_log1p(train_x[benign_mask][:, keep_idx])
    val_76_log = signed_log1p(val_x[:, keep_idx])
    l1_scaled_model.fit(train_76_log)
    l1_scaled_scores = -l1_scaled_model.decision_function(val_76_log)

    actual_mal = (val_y == "MALICIOUS").astype(int)
    raw_pr = float(average_precision_score(actual_mal, l1_raw_scores))
    raw_roc = float(roc_auc_score(actual_mal, l1_raw_scores))
    scaled_pr = float(average_precision_score(actual_mal, l1_scaled_scores))
    scaled_roc = float(roc_auc_score(actual_mal, l1_scaled_scores))

    if scaled_pr > raw_pr:
        chosen_l1_name = "isoforest_76_log_robust"
        chosen_l1_model = l1_scaled_model
        chosen_l1_scores = l1_scaled_scores
        chosen_l1_preprocess = "signed_log1p"
    else:
        chosen_l1_name = "isoforest_76_raw"
        chosen_l1_model = l1_raw_model
        chosen_l1_scores = l1_raw_scores
        chosen_l1_preprocess = "raw"

    # Layer 2: locked P0 supervised ExtraTrees-80 binary (Brute Force patterns)
    l2_model = load(P0_MODEL_PATH)
    mal_idx = list(l2_model.classes_).index("MALICIOUS")
    l2_scores = l2_model.predict_proba(val_x)[:, mal_idx]

    # Calibrate independent benign-quantile thresholds (zero attack-label peeking!)
    l1_thr_05 = pick_threshold_at_fpr(chosen_l1_scores, val_y, max_fpr=0.005)
    l2_thr_05 = pick_threshold_at_fpr(l2_scores, val_y, max_fpr=0.005)
    fusion_1pct = evaluate_fusion_split(
        "dual_or_budget_1pct (0.5% + 0.5% benign-quantile)",
        val_y, val_raw, chosen_l1_scores, l1_thr_05, l2_scores, l2_thr_05,
    )

    l1_thr_25 = pick_threshold_at_fpr(chosen_l1_scores, val_y, max_fpr=0.025)
    l2_thr_25 = pick_threshold_at_fpr(l2_scores, val_y, max_fpr=0.025)
    fusion_5pct = evaluate_fusion_split(
        "dual_or_budget_5pct (2.5% + 2.5% benign-quantile)",
        val_y, val_raw, chosen_l1_scores, l1_thr_25, l2_scores, l2_thr_25,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    l1_out = args.output_dir / "layer1_anomaly_model.joblib"
    dump(chosen_l1_model, l1_out)
    (args.output_dir / "layer1_features.json").write_text(
        json.dumps(cols_76, indent=2), encoding="utf-8"
    )
    (args.output_dir / "seen_feature_signatures.txt").write_text(
        "\n".join(sorted(data["seen_feature_sigs"])) + "\n", encoding="utf-8"
    )

    post_sha = file_sha256(BASELINE_MODEL_PATH)
    if post_sha != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(f"CRITICAL: live baseline changed: {post_sha}")

    report = {
        "experiment_id": "dual_layer_detector",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit_sha(),
        "test_evaluated": False,
        "live_model_modified": False,
        "baseline_model_sha256_verified": post_sha,
        "layer1_selection_on_wednesday": {
            "isoforest_76_raw": {"roc_auc": raw_roc, "pr_auc": raw_pr},
            "isoforest_76_log_robust": {"roc_auc": scaled_roc, "pr_auc": scaled_pr},
            "selected": chosen_l1_name,
            "preprocess": chosen_l1_preprocess,
            "model_sha256": file_sha256(l1_out),
        },
        "layer2_reference": {
            "model_path": str(P0_MODEL_PATH),
            "model_sha256": file_sha256(P0_MODEL_PATH),
            "feature_count": 78,
        },
        "calibration_method": "Benign-only empirical quantile on overlap-free Wednesday (zero attack-label peeking)",
        "validation_fusion_1pct_budget": fusion_1pct,
        "validation_fusion_5pct_budget": fusion_5pct,
        "limitations": [
            "Thursday-Friday was NOT read during fitting or threshold calibration.",
            "Because Thursday-Friday was already inspected once in P2, any later Thu-Fri check on this artifact must be labeled post_p2_benchmark_reference.",
            "Live production model best_feature_classifier.joblib was NOT modified or replaced.",
        ],
    }
    (args.output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
