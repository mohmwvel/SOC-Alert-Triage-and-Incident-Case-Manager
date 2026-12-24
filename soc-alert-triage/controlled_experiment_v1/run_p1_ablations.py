"""Isolated P1 ablations & anomaly baseline on the exact P0 clean Wednesday split.

Candidates evaluated on natural, overlap-free Wednesday (602,449 unique rows):
  1. raw78_binary_control     (reuses locked P0 metrics if present)
  2. ablation_76_no_port_dup  (ExtraTrees-80 binary, drops Destination Port & Fwd Header Length.1)
  3. engineered_89_binary     (ExtraTrees-80 binary, 89 engineered features from improve_soc_detection.py)
  4. isoforest_78_benign_only (IsolationForest trained ONLY on 60k Mon-Tue BENIGN flows)

Thursday-Friday protected test files are STRICTLY FORBIDDEN here.
All outputs are written under:
  testing-data/cic-ids2017/controlled_experiment_v1/p1_ablations/
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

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
    create_extratrees80_pipeline,
    file_sha256,
    git_commit_sha,
    load_feature_columns,
    per_raw_label_breakdown,
    prepare_splits,
    sweep_thresholds,
)

DATA_DIR = APP_DIR / "testing-data" / "cic-ids2017"
P0_REPORT_PATH = DATA_DIR / "controlled_experiment_v1" / "raw78_binary_control" / "validation_report.json"
DEFAULT_OUTPUT_DIR = DATA_DIR / "controlled_experiment_v1" / "p1_ablations"
DROP_FOR_76 = ("Destination Port", "Fwd Header Length.1")


def _engineer_matrix(arr: np.ndarray, base_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Vectorized version of improve_soc_detection.engineer_features on canonical 78 cols."""
    idx = {name: i for i, name in enumerate(base_cols)}
    extra_arrays: list[np.ndarray] = []
    extra_names: list[str] = []

    def add_ratio(num: str, den: str, name: str) -> None:
        if num in idx and den in idx:
            val = arr[:, idx[num]] / (np.abs(arr[:, idx[den]]) + 1.0)
            extra_arrays.append(val)
            extra_names.append(name)

    add_ratio("Total Fwd Packets", "Total Backward Packets", "Fwd_Back_Packet_Ratio")
    add_ratio("Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd_Back_Byte_Ratio")
    add_ratio("Fwd Packet Length Mean", "Bwd Packet Length Mean", "Fwd_Back_Packet_Mean_Ratio")
    add_ratio("Flow IAT Mean", "Flow Duration", "IAT_Duration_Ratio")
    add_ratio("Active Mean", "Idle Mean", "Active_Idle_Ratio")

    for src, dst in (
        ("Flow Duration", "Log_Flow_Duration"),
        ("Flow Bytes/s", "Log_Flow_Bytes_Per_Second"),
        ("Flow Packets/s", "Log_Flow_Packets_Per_Second"),
    ):
        if src in idx:
            clipped = np.clip(arr[:, idx[src]], a_min=0.0, a_max=None)
            logged = np.where(np.isnan(clipped), 0.0, np.log1p(clipped))
            extra_arrays.append(logged)
            extra_names.append(dst)

    flag_cols = [
        "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
        "PSH Flag Count", "FIN Flag Count", "URG Flag Count",
    ]
    present = [idx[c] for c in flag_cols if c in idx]
    if present:
        flag_sum = np.nansum(arr[:, present], axis=1)
        extra_arrays.append(flag_sum)
        extra_names.append("TCP_Control_Flag_Sum")

    if "Destination Port" in idx:
        dport = arr[:, idx["Destination Port"]]
        extra_arrays.append(((dport >= 0) & (dport <= 1023)).astype(np.float64))
        extra_names.append("Destination_Port_Well_Known")
        extra_arrays.append(((dport >= 1024) & (dport <= 49151)).astype(np.float64))
        extra_names.append("Destination_Port_Registered")

    out = np.column_stack([arr] + extra_arrays) if extra_arrays else arr.copy()
    out[~np.isfinite(out)] = np.nan
    return out, list(base_cols) + extra_names


def _score_and_record(
    name: str,
    model,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_raw_labels: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    scores: np.ndarray,
    score_direction: str = "probability",
    thresholds: list[float] | None = None,
    notes: str = "",
) -> dict:
    actual_mal = (val_y == "MALICIOUS").astype(int)
    roc_auc = float(roc_auc_score(actual_mal, scores))
    pr_auc = float(average_precision_score(actual_mal, scores))

    if thresholds is None:
        if score_direction == "anomaly_score":
            # Use quantile-based sweep on validation scores for IsolationForest
            qs = np.linspace(0.50, 0.999, 100)
            thresholds = sorted({float(np.quantile(scores, q)) for q in qs})
        else:
            thresholds = [round(i / 100.0, 2) for i in range(1, 100)]

    sweep_df, primary, secondary, _ = sweep_thresholds(val_y, scores, thresholds=thresholds)

    primary_breakdown = (
        per_raw_label_breakdown(val_raw_labels, scores >= primary["threshold"])
        if primary.get("constraint_satisfied")
        else {}
    )
    secondary_breakdown = (
        per_raw_label_breakdown(val_raw_labels, scores >= secondary["threshold"])
        if secondary.get("constraint_satisfied")
        else {}
    )
    primary_cm = (
        confusion_matrix(
            val_y,
            np.where(scores >= primary["threshold"], "MALICIOUS", "BENIGN"),
            labels=["BENIGN", "MALICIOUS"],
        ).tolist()
        if primary.get("constraint_satisfied")
        else None
    )

    cand_dir = output_dir / name
    cand_dir.mkdir(parents=True, exist_ok=True)
    model_path = cand_dir / "model.joblib"
    feat_path = cand_dir / "feature_columns.json"
    sweep_path = cand_dir / "threshold_sweep.csv"

    dump(model, model_path)
    feat_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    sweep_df.to_csv(sweep_path, index=False)

    return {
        "candidate": name,
        "feature_count": len(feature_names),
        "score_direction": score_direction,
        "model_path": str(model_path),
        "model_sha256": file_sha256(model_path),
        "feature_columns_path": str(feat_path),
        "feature_columns_sha256": file_sha256(feat_path),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "primary_fpr_le_1pct": primary,
        "primary_confusion_matrix": primary_cm,
        "primary_per_raw_label": primary_breakdown,
        "secondary_fpr_le_5pct": secondary,
        "secondary_per_raw_label": secondary_breakdown,
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign-per-day", type=int, default=DEFAULT_BENIGN_PER_DAY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    pre_sha = file_sha256(BASELINE_MODEL_PATH)
    if pre_sha != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(f"Baseline SHA mismatch before P1: {pre_sha}")

    for name in TRAIN_FILES + VALIDATION_FILES:
        assert_not_protected_test_file(name)

    base_cols = load_feature_columns(BASELINE_FEATURES_PATH)
    train_paths = [ORIGINAL_DIR / name for name in TRAIN_FILES]
    val_paths = [ORIGINAL_DIR / name for name in VALIDATION_FILES]

    data = prepare_splits(
        train_paths=train_paths,
        validation_paths=val_paths,
        feature_columns=base_cols,
        benign_per_day=args.benign_per_day,
        random_state=args.seed,
    )

    train_x = data["train_x"]
    train_y = data["train_y"]
    val_x = data["val_x"]
    val_y = data["val_y"]
    val_raw = data["val_raw_labels"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Persist seen signatures for downstream single-shot evaluation
    sigs_path = args.output_dir / "seen_feature_signatures.txt"
    sigs_path.write_text("\n".join(sorted(data["seen_feature_sigs"])) + "\n", encoding="utf-8")

    candidates: list[dict] = []

    # 1. Include P0 raw-78 reference
    p0_ref = None
    if P0_REPORT_PATH.exists():
        p0_data = json.loads(P0_REPORT_PATH.read_text(encoding="utf-8"))
        vm = p0_data["validation_metrics"]
        p0_ref = {
            "candidate": "raw78_binary_control",
            "feature_count": 78,
            "score_direction": "probability",
            "model_path": str(P0_REPORT_PATH.parent / "model.joblib"),
            "model_sha256": p0_data["model"]["model_sha256"],
            "feature_columns_path": str(P0_REPORT_PATH.parent / "feature_columns.json"),
            "feature_columns_sha256": p0_data["model"]["feature_columns_sha256"],
            "roc_auc": vm["roc_auc"],
            "pr_auc": vm["pr_auc"],
            "primary_fpr_le_1pct": vm["primary_fpr_le_1pct"],
            "primary_confusion_matrix": vm["primary_confusion_matrix"],
            "primary_per_raw_label": vm["primary_per_raw_label"],
            "secondary_fpr_le_5pct": vm["secondary_fpr_le_5pct"],
            "secondary_per_raw_label": vm["secondary_per_raw_label"],
            "notes": "P0 baseline control (reused).",
        }
        candidates.append(p0_ref)

    # 2. Ablation: 76 features (drop Destination Port & Fwd Header Length.1)
    keep_idx = [i for i, c in enumerate(base_cols) if c not in DROP_FOR_76]
    cols_76 = [base_cols[i] for i in keep_idx]
    model_76 = create_extratrees80_pipeline(n_estimators=80, random_state=args.seed, n_jobs=-1)
    model_76.fit(train_x[:, keep_idx], train_y)
    mal_idx = list(model_76.classes_).index("MALICIOUS")
    scores_76 = model_76.predict_proba(val_x[:, keep_idx])[:, mal_idx]
    candidates.append(_score_and_record(
        "ablation_76_no_port_dup",
        model_76,
        val_x[:, keep_idx],
        val_y,
        val_raw,
        cols_76,
        args.output_dir,
        scores_76,
        notes="Drops Destination Port and duplicate Fwd Header Length.1.",
    ))

    # 3. Engineered 89 features on the exact same clean split
    train_89, cols_89 = _engineer_matrix(train_x, base_cols)
    val_89, _ = _engineer_matrix(val_x, base_cols)
    model_89 = create_extratrees80_pipeline(n_estimators=80, random_state=args.seed, n_jobs=-1)
    model_89.fit(train_89, train_y)
    mal_idx_89 = list(model_89.classes_).index("MALICIOUS")
    scores_89 = model_89.predict_proba(val_89)[:, mal_idx_89]
    candidates.append(_score_and_record(
        "engineered_89_binary",
        model_89,
        val_89,
        val_y,
        val_raw,
        cols_89,
        args.output_dir,
        scores_89,
        notes="89 engineered features (ratios/logs/TCP flag sum/port flags) on clean natural Wed.",
    ))

    # 4. Unsupervised IsolationForest trained ONLY on Mon-Tue BENIGN (60k)
    benign_mask = train_y == "BENIGN"
    iso_78 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", IsolationForest(
            n_estimators=200,
            max_samples=4096,
            contamination="auto",
            random_state=args.seed,
            n_jobs=-1,
        )),
    ])
    iso_78.fit(train_x[benign_mask])
    # Higher score = more anomalous (-score_samples)
    iso_scores = -iso_78.decision_function(val_x)
    candidates.append(_score_and_record(
        "isoforest_78_benign_only",
        iso_78,
        val_x,
        val_y,
        val_raw,
        base_cols,
        args.output_dir,
        iso_scores,
        score_direction="anomaly_score",
        notes="Unsupervised anomaly baseline fit ONLY on 60k Mon-Tue BENIGN flows; no attack labels used.",
    ))

    # 5. Unsupervised IsolationForest on 76 port-free features
    iso_76 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", IsolationForest(
            n_estimators=200,
            max_samples=4096,
            contamination="auto",
            random_state=args.seed,
            n_jobs=-1,
        )),
    ])
    iso_76.fit(train_x[benign_mask][:, keep_idx])
    iso76_scores = -iso_76.decision_function(val_x[:, keep_idx])
    candidates.append(_score_and_record(
        "isoforest_76_benign_only",
        iso_76,
        val_x[:, keep_idx],
        val_y,
        val_raw,
        cols_76,
        args.output_dir,
        iso76_scores,
        score_direction="anomaly_score",
        notes="Unsupervised anomaly baseline on 76 port-free features fit ONLY on 60k Mon-Tue BENIGN.",
    ))

    # Select winner strictly on Wednesday validation: F1 @ FPR<=1%, tie-break PR-AUC, then ROC-AUC
    def rank_key(item: dict) -> tuple:
        p = item["primary_fpr_le_1pct"]
        f1 = p.get("f1", -1.0) if p.get("constraint_satisfied") else -1.0
        return (f1, item["pr_auc"], item["roc_auc"])

    ranked = sorted(candidates, key=rank_key, reverse=True)
    winner = ranked[0]

    # Stacking decision gate (Wednesday only)
    p0_f1 = p0_ref["primary_fpr_le_1pct"]["f1"] if p0_ref else 0.0
    p0_pr = p0_ref["pr_auc"] if p0_ref else 0.0
    stacking_note = (
        "Not activated: supervised stacking cannot be honestly trained on Mon-Tue "
        "because Mon-Tue contains only Brute Force while Wednesday contains only DoS/Heartbleed; "
        "fitting a meta-learner on Wednesday would leak validation labels."
    )
    stacking_justified = False

    post_sha = file_sha256(BASELINE_MODEL_PATH)
    if post_sha != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(f"CRITICAL: Live baseline SHA changed during P1: {post_sha}")

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = {
        "experiment_id": "p1_ablations",
        "created_at": timestamp,
        "git_commit": git_commit_sha(),
        "status": "validation_complete_test_unread",
        "test_evaluated": False,
        "live_model_modified": False,
        "baseline_model_sha256_verified": post_sha,
        "validation_split": "Wednesday-workingHours.pcap_ISCX.csv (natural, overlap-free, 602,449 rows)",
        "selection_criterion": "Maximize Wednesday F1 at FPR <= 1.0%, tie-break PR-AUC then ROC-AUC",
        "candidates": ranked,
        "selected_winner": winner["candidate"],
        "delta_vs_p0_raw78": {
            "f1_at_fpr_le_1pct": winner["primary_fpr_le_1pct"].get("f1", 0.0) - p0_f1,
            "pr_auc": winner["pr_auc"] - p0_pr,
        },
        "stacking_decision": {
            "activated": stacking_justified,
            "reason": stacking_note,
        },
    }

    locked = {
        "experiment_id": "p1_selected_winner",
        "locked_at": timestamp,
        "git_commit": report["git_commit"],
        "status": "locked_awaiting_single_shot_test",
        "test_evaluated": False,
        "baseline_model_sha256": post_sha,
        "candidate": winner["candidate"],
        "feature_count": winner["feature_count"],
        "score_direction": winner["score_direction"],
        "model_path": winner["model_path"],
        "model_sha256": winner["model_sha256"],
        "feature_columns_path": winner["feature_columns_path"],
        "feature_columns_sha256": winner["feature_columns_sha256"],
        "seen_feature_signatures_path": str(sigs_path),
        "primary_threshold_fpr_le_1pct": winner["primary_fpr_le_1pct"].get("threshold"),
        "secondary_threshold_fpr_le_5pct": winner["secondary_fpr_le_5pct"].get("threshold"),
        "validation_f1_fpr_le_1pct": winner["primary_fpr_le_1pct"].get("f1"),
        "validation_pr_auc": winner["pr_auc"],
        "validation_roc_auc": winner["roc_auc"],
    }

    (args.output_dir / "p1_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "locked_config.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    # Compact summary stdout
    summary_rows = [
        {
            "candidate": c["candidate"],
            "feats": c["feature_count"],
            "roc_auc": round(c["roc_auc"], 4),
            "pr_auc": round(c["pr_auc"], 4),
            "thr_1pct": c["primary_fpr_le_1pct"].get("threshold"),
            "f1_1pct": round(c["primary_fpr_le_1pct"].get("f1", 0.0), 4),
            "rec_1pct": round(c["primary_fpr_le_1pct"].get("recall", 0.0), 4),
            "prec_1pct": round(c["primary_fpr_le_1pct"].get("precision", 0.0), 4),
            "fpr_1pct": round(c["primary_fpr_le_1pct"].get("false_positive_rate", 0.0), 4),
            "f1_5pct": round(c["secondary_fpr_le_5pct"].get("f1", 0.0), 4),
            "rec_5pct": round(c["secondary_fpr_le_5pct"].get("recall", 0.0), 4),
        }
        for c in ranked
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSelected winner (Wednesday only): {winner['candidate']}")
    print(f"Stacking activated: {stacking_justified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
