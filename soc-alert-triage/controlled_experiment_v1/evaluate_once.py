"""Single-shot locked Thursday-Friday test evaluation for controlled experiments.

Safeguards:
  1. Requires --confirm-single-use flag.
  2. Requires a valid locked_config.json produced on Wednesday validation only.
  3. Verifies SHA-256 of the live baseline model, locked candidate model, and feature list.
  4. Atomically reserves test_evaluation_lock.json before reading test rows and
     REFUSES to run twice against the same experiment directory.
  5. Removes any Thursday-Friday rows whose 78-feature signature appeared in
     Mon-Tue or Wed, deduplicates within Thu-Fri, and reports binary + per-attack metrics.
  6. Never modifies models, thresholds, live app, or existing reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(APP_DIR))

from controlled_experiment_v1.run_p1_ablations import _engineer_matrix  # noqa: E402
from controlled_experiment_v1.run_raw78_control import (  # noqa: E402
    BASELINE_FEATURES_PATH,
    BASELINE_MODEL_PATH,
    EXPECTED_BASELINE_SHA256,
    ORIGINAL_DIR,
    category_for_label,
    compute_binary_metrics,
    file_sha256,
    git_commit_sha,
    hash_feature_rows,
    load_feature_columns,
    to_canonical_float64,
)
from dataset_manager.integrity import verify_json_hash_manifest  # noqa: E402

TEST_FILES = (
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
DATA_DIR = APP_DIR / "testing-data" / "cic-ids2017"
BASELINE_REPORT_PATH = DATA_DIR / "baseline_extratrees80.json"
CIC_REPORT_PATH = DATA_DIR / "cic_ids2017_report.json"
IMPROVEMENTS_REPORT_PATH = DATA_DIR / "soc_model_improvements.json"


def _load_unique_test(
    test_paths: list[Path],
    base_cols: list[str],
    forbidden_sigs: set[str],
    source_manifest_path: Path,
    chunksize: int = 100_000,
) -> dict:
    """Load deduplicated, overlap-free Thursday-Friday test rows using canonical 78-feature hashes."""
    x_parts: list[np.ndarray] = []
    cat_parts: list[str] = []
    raw_parts: list[str] = []
    bin_parts: list[str] = []
    seen_test_sigs: set[str] = set()
    dup_against_train_val = 0
    dup_within_test = 0
    raw_rows = 0
    file_hashes = verify_json_hash_manifest(
        {path.name: path for path in test_paths},
        source_manifest_path,
        context="CIC-IDS2017 test",
    )

    for path in test_paths:
        for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize, low_memory=False):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Label" not in chunk.columns:
                raise RuntimeError(f"{path.name} is missing Label column")
            raw_rows += len(chunk)
            labels = chunk["Label"].fillna("").map(lambda v: str(v).strip())
            arr = to_canonical_float64(chunk, base_cols)
            sigs = hash_feature_rows(arr)
            cats = labels.map(category_for_label).tolist()

            keep_idx = []
            for idx, (sig, r_lbl, cat) in enumerate(zip(sigs, labels.tolist(), cats)):
                if sig in forbidden_sigs:
                    dup_against_train_val += 1
                    continue
                if sig in seen_test_sigs:
                    dup_within_test += 1
                    continue
                seen_test_sigs.add(sig)
                keep_idx.append(idx)
                cat_parts.append(cat)
                raw_parts.append(r_lbl)
                bin_parts.append("BENIGN" if cat == "BENIGN" else "MALICIOUS")

            if keep_idx:
                x_parts.append(arr[keep_idx])

    if not x_parts:
        raise RuntimeError("No unseen test rows remained after deduplication")

    return {
        "x": np.vstack(x_parts),
        "categories": np.array(cat_parts, dtype=object),
        "raw_labels": np.array(raw_parts, dtype=object),
        "binary_labels": np.array(bin_parts, dtype=object),
        "audit": {
            "test_files": list(file_hashes.keys()),
            "test_file_sha256": file_hashes,
            "raw_rows": raw_rows,
            "duplicates_against_train_or_validation": dup_against_train_val,
            "duplicates_within_test": dup_within_test,
            "evaluated_unique_rows": int(len(bin_parts)),
            "benign_rows": int(sum(1 for b in bin_parts if b == "BENIGN")),
            "malicious_rows": int(sum(1 for b in bin_parts if b == "MALICIOUS")),
        },
    }


def _score_model(
    model,
    x_base: np.ndarray,
    base_cols: list[str],
    model_cols: list[str],
    score_direction: str,
) -> np.ndarray:
    if len(model_cols) == len(base_cols) and model_cols == base_cols:
        x_in = x_base
    elif len(model_cols) == 89:
        x_eng, eng_cols = _engineer_matrix(x_base, base_cols)
        idx = [eng_cols.index(c) for c in model_cols]
        x_in = x_eng[:, idx]
    else:
        col_to_idx = {c: i for i, c in enumerate(base_cols)}
        idx = [col_to_idx[c] for c in model_cols]
        x_in = x_base[:, idx]

    if score_direction == "anomaly_score":
        return -model.decision_function(x_in)
    mal_idx = list(model.classes_).index("MALICIOUS")
    return model.predict_proba(x_in)[:, mal_idx]


def _per_attack_recall(categories: np.ndarray, predicted_malicious: np.ndarray) -> dict[str, dict]:
    result = {}
    for cat in ("DDoS", "Port Scan", "Web Attack", "Bot", "Infiltration", "DoS", "Brute Force", "Heartbleed"):
        mask = categories == cat
        support = int(mask.sum())
        caught = int(predicted_malicious[mask].sum()) if support else 0
        result[cat] = {
            "support": support,
            "caught_as_malicious": caught,
            "missed_as_benign": support - caught,
            "binary_recall": float(caught / support) if support else 0.0,
        }
    return result


def _reserve_single_shot_lock(sentinel_path: Path) -> None:
    try:
        with sentinel_path.open("x", encoding="utf-8") as sentinel_file:
            json.dump(
                {
                    "status": "evaluation_started",
                    "reserved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                sentinel_file,
            )
    except FileExistsError as err:
        raise RuntimeError(
            f"Single-shot lock already triggered: {sentinel_path}. "
            "Refusing to re-evaluate Thursday-Friday test data."
        ) from err


def evaluate_locked_experiment(
    experiment_dir: Path,
    *,
    original_dir: Path = ORIGINAL_DIR,
    base_features_path: Path = BASELINE_FEATURES_PATH,
    verify_baseline: bool = True,
    test_file_names: tuple[str, ...] = TEST_FILES,
) -> dict:
    lock_config_path = experiment_dir / "locked_config.json"
    sentinel_path = experiment_dir / "test_evaluation_lock.json"
    report_path = experiment_dir / "test_evaluation_report.json"

    if sentinel_path.exists():
        raise RuntimeError(
            f"Single-shot lock already triggered: {sentinel_path}. "
            "Refusing to re-evaluate Thursday-Friday test data."
        )
    if not lock_config_path.exists():
        raise RuntimeError(f"Missing locked_config.json in {experiment_dir}")

    if verify_baseline:
        baseline_sha = file_sha256(BASELINE_MODEL_PATH)
        if baseline_sha != EXPECTED_BASELINE_SHA256:
            raise RuntimeError(f"Baseline SHA-256 mismatch: {baseline_sha}")
    else:
        baseline_sha = "skipped"

    locked = json.loads(lock_config_path.read_text(encoding="utf-8"))
    model_path = Path(locked["model_path"])
    feat_path = Path(locked["feature_columns_path"])
    sigs_path = Path(locked["seen_feature_signatures_path"])

    if file_sha256(model_path) != locked["model_sha256"]:
        raise RuntimeError("Locked model SHA-256 does not match model file on disk")
    if file_sha256(feat_path) != locked["feature_columns_sha256"]:
        raise RuntimeError("Locked feature_columns SHA-256 does not match file on disk")

    base_cols = load_feature_columns(base_features_path)
    model_cols = json.loads(feat_path.read_text(encoding="utf-8"))
    forbidden_sigs = {
        line.strip() for line in sigs_path.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    score_direction = locked.get("score_direction", "probability")
    thr_1pct = locked.get("primary_threshold_fpr_le_1pct")
    thr_5pct = locked.get("secondary_threshold_fpr_le_5pct")
    test_paths = [original_dir / name for name in test_file_names]
    _reserve_single_shot_lock(sentinel_path)
    test_data = _load_unique_test(
        test_paths,
        base_cols,
        forbidden_sigs,
        DATA_DIR / "import_manifest.json",
    )

    model = load(model_path)
    scores = _score_model(model, test_data["x"], base_cols, model_cols, score_direction)
    actual_mal = test_data["binary_labels"] == "MALICIOUS"

    roc_auc = float(roc_auc_score(actual_mal.astype(int), scores))
    pr_auc = float(average_precision_score(actual_mal.astype(int), scores))

    def eval_at(threshold: float | None) -> dict | None:
        if threshold is None:
            return None
        pred_mal = scores >= float(threshold)
        cm = confusion_matrix(
            test_data["binary_labels"],
            np.where(pred_mal, "MALICIOUS", "BENIGN"),
            labels=["BENIGN", "MALICIOUS"],
        ).tolist()
        return {
            "threshold": float(threshold),
            "metrics": compute_binary_metrics(actual_mal, pred_mal),
            "confusion_matrix": cm,
            "per_attack_recall": _per_attack_recall(test_data["categories"], pred_mal),
        }

    primary_eval = eval_at(thr_1pct)
    secondary_eval = eval_at(thr_5pct)

    references = {}
    if BASELINE_REPORT_PATH.exists():
        references["baseline_extratrees80_multiclass_mon_tue"] = json.loads(
            BASELINE_REPORT_PATH.read_text(encoding="utf-8")
        )
    if CIC_REPORT_PATH.exists():
        cic_rep = json.loads(CIC_REPORT_PATH.read_text(encoding="utf-8"))
        references["cic_feature_classifier_mon_wed_different_split"] = cic_rep.get("binary_soc_metrics")
    if IMPROVEMENTS_REPORT_PATH.exists():
        imp_rep = json.loads(IMPROVEMENTS_REPORT_PATH.read_text(encoding="utf-8"))
        references["prior_binary_89feat_balanced_val"] = imp_rep.get("binary_detector", {}).get("binary_metrics")

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = {
        "experiment_id": locked.get("experiment_id"),
        "candidate": locked.get("candidate", locked.get("experiment_id")),
        "evaluated_at": timestamp,
        "git_commit": git_commit_sha(),
        "single_shot_lock_applied": True,
        "thresholds_locked_before_test": True,
        "live_model_modified": False,
        "baseline_model_sha256_verified": baseline_sha,
        "locked_model_sha256": locked["model_sha256"],
        "score_direction": score_direction,
        "feature_count": len(model_cols),
        "test_audit": test_data["audit"],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "primary_fpr_le_1pct_locked_threshold": primary_eval,
        "secondary_fpr_le_5pct_locked_threshold": secondary_eval,
        "reference_comparisons": references,
        "limitations": [
            "DDoS, Port Scan, Web Attack, Bot, and Infiltration have ZERO supervised training examples in Mon-Tue.",
            "DoS, Brute Force, and Heartbleed have ZERO test examples in Thu-Fri.",
            "Thursday-Friday was evaluated ONCE using thresholds locked strictly on Wednesday validation.",
            "No live model replacement or activation was performed.",
        ],
    }

    sentinel = {
        "locked_at": timestamp,
        "experiment_id": report["experiment_id"],
        "candidate": report["candidate"],
        "model_sha256": locked["model_sha256"],
        "report_path": str(report_path),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sentinel_path.write_text(json.dumps(sentinel, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Single-shot locked Thursday-Friday evaluator."
    )
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--confirm-single-use", action="store_true")
    args = parser.parse_args()

    if not args.confirm_single_use:
        print(
            "ERROR: Refusing to open protected Thursday-Friday test data without "
            "--confirm-single-use.",
            file=sys.stderr,
        )
        return 1

    report = evaluate_locked_experiment(args.experiment_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
