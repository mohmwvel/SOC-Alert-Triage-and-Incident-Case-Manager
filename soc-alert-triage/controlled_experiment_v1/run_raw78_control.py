"""Isolated P0 control experiment: 78-feature ExtraTrees-80 binary detector.

Training:   Monday-Tuesday (30,000 random unique BENIGN/day + all unique Brute Force)
Validation: Wednesday (natural distribution, zero balancing, zero train-val overlap)
Test:       Thursday-Friday (STRICTLY FORBIDDEN - never opened, read, or referenced)

All outputs are written only to:
  testing-data/cic-ids2017/controlled_experiment_v1/raw78_binary_control/
Live models, reports, datasets, and Dataset Manager state are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline


SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "testing-data" / "cic-ids2017"
ORIGINAL_DIR = DATA_DIR / "original"
BASELINE_MODEL_PATH = DATA_DIR / "best_feature_classifier.joblib"
BASELINE_FEATURES_PATH = DATA_DIR / "best_feature_columns.json"
EXPECTED_BASELINE_SHA256 = (
    "f29375786ff04da745b47dc9e3865ef65f081af0d09a0807b248e1bcb6dbd77e"
)
DEFAULT_OUTPUT_DIR = DATA_DIR / "controlled_experiment_v1" / "raw78_binary_control"

TRAIN_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
)
VALIDATION_FILES = ("Wednesday-workingHours.pcap_ISCX.csv",)
FORBIDDEN_MARKERS = ("thursday", "friday")
EXCLUDED_COLUMNS = {"Label", "Timestamp", "Source IP", "Destination IP"}
DEFAULT_BENIGN_PER_DAY = 30_000
DEFAULT_SEED = 42


def assert_not_protected_test_file(file_name: str) -> None:
    """Fail closed if any Thursday or Friday capture file is passed."""
    lowered = str(file_name).lower()
    if any(marker in lowered for marker in FORBIDDEN_MARKERS):
        raise RuntimeError(f"Refusing to open protected test file: {file_name}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=APP_DIR.parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def load_feature_columns(path: Path = BASELINE_FEATURES_PATH) -> list[str]:
    columns = json.loads(path.read_text(encoding="utf-8"))
    if len(columns) != 78:
        raise RuntimeError(f"Expected 78 original CIC features, got {len(columns)}")
    forbidden = set(columns) & EXCLUDED_COLUMNS
    if forbidden:
        raise RuntimeError(f"Feature list contains excluded columns: {sorted(forbidden)}")
    return columns


def category_for_label(label: str) -> str:
    normalised = str(label).strip()
    if normalised.lower() == "benign":
        return "BENIGN"
    if normalised.startswith("Web Attack"):
        return "Web Attack"
    mapping = {
        "DDoS": "DDoS",
        "DoS Hulk": "DoS",
        "DoS GoldenEye": "DoS",
        "DoS slowloris": "DoS",
        "DoS Slowhttptest": "DoS",
        "FTP-Patator": "Brute Force",
        "SSH-Patator": "Brute Force",
        "PortScan": "Port Scan",
        "Bot": "Bot",
        "Infiltration": "Infiltration",
        "Heartbleed": "Heartbleed",
    }
    return mapping.get(normalised, "Unsupported")


def to_canonical_float64(frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Convert selected numeric columns to canonical float64 array.

    Replaces inf/-inf with NaN and normalizes -0.0 to +0.0 so identical numeric
    rows always produce identical bytes for hashing.
    """
    numeric = frame.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    arr = numeric.to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    arr[arr == 0.0] = 0.0
    # Ensure a single canonical quiet-NaN bit pattern across all NaNs.
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr[nan_mask] = np.float64("nan")
    return np.ascontiguousarray(arr)


def hash_feature_rows(arr: np.ndarray) -> list[str]:
    """Return SHA-256 hex digest for each row's canonical float64 bytes."""
    n_rows = arr.shape[0]
    row_view = arr.view(np.uint8).reshape(n_rows, -1)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in row_view]


def _scan_day_file(
    path: Path,
    feature_columns: list[str],
    chunksize: int = 100_000,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, dict]:
    """Load one capture CSV into canonical arrays with raw & binary labels."""
    assert_not_protected_test_file(path.name)
    if not path.exists():
        raise RuntimeError(f"Missing capture file: {path}")

    array_parts: list[np.ndarray] = []
    sig_parts: list[str] = []
    raw_label_parts: list[str] = []
    binary_label_parts: list[str] = []
    raw_rows = 0
    empty_labels = 0
    raw_class_counts: dict[str, int] = {}

    for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize, low_memory=False):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if "Label" not in chunk.columns:
            raise RuntimeError(f"{path.name} is missing Label column")
        labels = chunk["Label"].fillna("").map(lambda value: str(value).strip())
        valid_mask = labels.ne("")
        empty_labels += int((~valid_mask).sum())
        raw_rows += len(chunk)
        if not valid_mask.any():
            continue
        chunk = chunk.loc[valid_mask]
        labels = labels.loc[valid_mask]

        arr = to_canonical_float64(chunk, feature_columns)
        sigs = hash_feature_rows(arr)
        categories = labels.map(category_for_label)
        binary = np.where(categories.to_numpy() == "BENIGN", "BENIGN", "MALICIOUS")

        for lbl, count in labels.value_counts().items():
            raw_class_counts[str(lbl)] = raw_class_counts.get(str(lbl), 0) + int(count)

        array_parts.append(arr)
        sig_parts.extend(sigs)
        raw_label_parts.extend(labels.tolist())
        binary_label_parts.extend(binary.tolist())

    if not array_parts:
        empty_arr = np.empty((0, len(feature_columns)), dtype=np.float64)
        return empty_arr, [], np.array([], dtype=object), np.array([], dtype=object), {
            "file": path.name,
            "raw_rows": raw_rows,
            "empty_labels": empty_labels,
            "raw_label_counts": raw_class_counts,
        }

    return (
        np.vstack(array_parts),
        sig_parts,
        np.array(raw_label_parts, dtype=object),
        np.array(binary_label_parts, dtype=object),
        {
            "file": path.name,
            "raw_rows": raw_rows,
            "empty_labels": empty_labels,
            "raw_label_counts": raw_class_counts,
        },
    )


def prepare_splits(
    train_paths: list[Path],
    validation_paths: list[Path],
    feature_columns: list[str],
    benign_per_day: int = DEFAULT_BENIGN_PER_DAY,
    random_state: int = DEFAULT_SEED,
    chunksize: int = 100_000,
) -> dict:
    """Build leakage-free Mon-Tue training and natural Wednesday validation splits."""
    for path in train_paths + validation_paths:
        assert_not_protected_test_file(path.name)

    rng = np.random.default_rng(random_state)

    # --- Pass 1: Train files (Monday, Tuesday) ---
    train_all_feature_sigs: set[str] = set()
    train_all_labeled_sigs: set[str] = set()
    train_sig_to_binary: dict[str, set[str]] = {}
    train_file_audits: list[dict] = []

    day_benign_indices: dict[str, list[tuple[np.ndarray, str]]] = {}
    train_benign_pool_x: list[np.ndarray] = []
    train_benign_pool_sigs: list[str] = []
    train_attack_x: list[np.ndarray] = []
    train_attack_y: list[str] = []
    train_attack_raw: list[str] = []
    train_attack_sigs: list[str] = []

    train_within_dup_rows = 0
    seen_train_sigs_ordered: set[str] = set()
    per_day_benign_sampled_counts: dict[str, int] = {}

    # Collect per-day unique non-conflicting records in two lightweight steps:
    # first compute label maps across ALL train rows so cross-day conflicts are caught.
    day_data = []
    for path in train_paths:
        arr, sigs, raw_labels, binary_labels, audit = _scan_day_file(
            path, feature_columns, chunksize=chunksize
        )
        audit["sha256"] = file_sha256(path)
        train_file_audits.append(audit)
        for sig, b_lbl in zip(sigs, binary_labels):
            train_all_feature_sigs.add(sig)
            train_all_labeled_sigs.add(f"{sig}|{b_lbl}")
            label_set = train_sig_to_binary.get(sig)
            if label_set is None:
                train_sig_to_binary[sig] = {b_lbl}
            else:
                label_set.add(b_lbl)
        day_data.append((path.name, arr, sigs, raw_labels, binary_labels))

    train_conflicting_sigs = {
        sig for sig, labels in train_sig_to_binary.items() if len(labels) > 1
    }

    for day_name, arr, sigs, raw_labels, binary_labels in day_data:
        unique_benign_pos = []
        unique_attack_pos = []
        for idx, (sig, b_lbl) in enumerate(zip(sigs, binary_labels)):
            if sig in train_conflicting_sigs:
                continue
            if sig in seen_train_sigs_ordered:
                train_within_dup_rows += 1
                continue
            seen_train_sigs_ordered.add(sig)
            if b_lbl == "BENIGN":
                unique_benign_pos.append(idx)
            else:
                unique_attack_pos.append(idx)

        if unique_benign_pos:
            n_avail = len(unique_benign_pos)
            n_take = min(benign_per_day, n_avail)
            chosen_local = rng.choice(n_avail, size=n_take, replace=False)
            chosen_local.sort()
            chosen_indices = [unique_benign_pos[i] for i in chosen_local]
            train_benign_pool_x.append(arr[chosen_indices])
            train_benign_pool_sigs.extend(sigs[i] for i in chosen_indices)
            per_day_benign_sampled_counts[day_name] = n_take
        else:
            per_day_benign_sampled_counts[day_name] = 0

        if unique_attack_pos:
            train_attack_x.append(arr[unique_attack_pos])
            train_attack_y.extend(binary_labels[i] for i in unique_attack_pos)
            train_attack_raw.extend(raw_labels[i] for i in unique_attack_pos)
            train_attack_sigs.extend(sigs[i] for i in unique_attack_pos)

    train_x_parts = train_benign_pool_x + train_attack_x
    if not train_x_parts:
        raise RuntimeError("No training samples remained after filtering")
    train_x = np.vstack(train_x_parts)
    n_benign_sampled = sum(len(part) for part in train_benign_pool_x)
    train_y = np.array(["BENIGN"] * n_benign_sampled + train_attack_y, dtype=object)
    train_raw_labels = np.array(["BENIGN"] * n_benign_sampled + train_attack_raw, dtype=object)
    sampled_train_sigs = set(train_benign_pool_sigs) | set(train_attack_sigs)

    # --- Pass 2: Validation files (Wednesday, natural distribution) ---
    val_file_audits: list[dict] = []
    val_sig_to_binary: dict[str, set[str]] = {}
    val_all_feature_sigs: set[str] = set()
    val_data = []

    for path in validation_paths:
        arr, sigs, raw_labels, binary_labels, audit = _scan_day_file(
            path, feature_columns, chunksize=chunksize
        )
        audit["sha256"] = file_sha256(path)
        val_file_audits.append(audit)
        for sig, b_lbl in zip(sigs, binary_labels):
            val_all_feature_sigs.add(sig)
            label_set = val_sig_to_binary.get(sig)
            if label_set is None:
                val_sig_to_binary[sig] = {b_lbl}
            else:
                label_set.add(b_lbl)
        val_data.append((path.name, arr, sigs, raw_labels, binary_labels))

    val_conflicting_sigs = {
        sig for sig, labels in val_sig_to_binary.items() if len(labels) > 1
    }

    # Cross-split overlaps (against FULL Mon-Tue train signatures)
    cross_feature_overlap_sigs = train_all_feature_sigs & val_all_feature_sigs
    cross_labeled_overlap_count = 0
    cross_conflicting_sigs: set[str] = set()
    for sig in cross_feature_overlap_sigs:
        t_labels = train_sig_to_binary[sig]
        v_labels = val_sig_to_binary[sig]
        if t_labels & v_labels:
            cross_labeled_overlap_count += len(t_labels & v_labels)
        if t_labels != v_labels or len(t_labels | v_labels) > 1:
            cross_conflicting_sigs.add(sig)

    val_keep_x: list[np.ndarray] = []
    val_keep_y: list[str] = []
    val_keep_raw: list[str] = []
    val_keep_sigs: set[str] = set()

    val_within_dup_rows = 0
    val_removed_train_overlap_rows = 0
    val_removed_conflicting_rows = 0
    val_natural_before_overlap_raw: dict[str, int] = {}
    val_natural_after_overlap_raw: dict[str, int] = {}

    seen_val_sigs: set[str] = set()
    for _, arr, sigs, raw_labels, binary_labels in val_data:
        keep_idx = []
        for idx, (sig, r_lbl, b_lbl) in enumerate(zip(sigs, raw_labels, binary_labels)):
            if sig in val_conflicting_sigs:
                val_removed_conflicting_rows += 1
                continue
            if sig in seen_val_sigs:
                val_within_dup_rows += 1
                continue
            seen_val_sigs.add(sig)
            val_natural_before_overlap_raw[str(r_lbl)] = (
                val_natural_before_overlap_raw.get(str(r_lbl), 0) + 1
            )
            if sig in train_all_feature_sigs:
                val_removed_train_overlap_rows += 1
                continue
            val_natural_after_overlap_raw[str(r_lbl)] = (
                val_natural_after_overlap_raw.get(str(r_lbl), 0) + 1
            )
            keep_idx.append(idx)
            val_keep_sigs.add(sig)
            val_keep_y.append(str(b_lbl))
            val_keep_raw.append(str(r_lbl))
        if keep_idx:
            val_keep_x.append(arr[keep_idx])

    if not val_keep_x:
        raise RuntimeError("No validation samples remained after overlap removal")
    val_x = np.vstack(val_keep_x)
    val_y = np.array(val_keep_y, dtype=object)
    val_raw_labels = np.array(val_keep_raw, dtype=object)

    # Sanity assertion: zero feature overlap between sampled train and final val
    assert len(sampled_train_sigs & val_keep_sigs) == 0
    assert len(train_all_feature_sigs & val_keep_sigs) == 0

    train_attack_raw_counts: dict[str, int] = {}
    for lbl in train_raw_labels:
        train_attack_raw_counts[str(lbl)] = train_attack_raw_counts.get(str(lbl), 0) + 1

    audit_summary = {
        "train_files": train_file_audits,
        "validation_files": val_file_audits,
        "protected_test_files_read": False,
        "sampling": {
            "benign_per_day_target": benign_per_day,
            "benign_sampled_by_day": per_day_benign_sampled_counts,
            "benign_sampled_total": n_benign_sampled,
            "attack_sampled_total": len(train_attack_y),
            "random_state": random_state,
            "validation_balanced": False,
        },
        "deduplication": {
            "hash_method": "SHA-256 of canonical float64 78-feature row bytes (inf->nan, -0.0->0.0)",
            "train_full_unique_feature_sigs": len(train_all_feature_sigs),
            "train_within_split_duplicate_rows_skipped": train_within_dup_rows,
            "validation_unique_feature_sigs_before_overlap_removal": len(seen_val_sigs),
            "validation_within_split_duplicate_rows_skipped": val_within_dup_rows,
            "validation_removed_train_overlap_unique_sigs": val_removed_train_overlap_rows,
            "cross_split_exact_feature_sig_overlaps": len(cross_feature_overlap_sigs),
            "cross_split_exact_labeled_sig_overlaps": cross_labeled_overlap_count,
            "final_train_validation_overlap": len(train_all_feature_sigs & val_keep_sigs),
        },
        "conflicting_label_collisions": {
            "within_train_unique_sigs": len(train_conflicting_sigs),
            "within_validation_unique_sigs": len(val_conflicting_sigs),
            "within_validation_rows_removed": val_removed_conflicting_rows,
            "cross_train_validation_unique_sigs": len(cross_conflicting_sigs),
        },
        "train_sampled_counts": {
            "total": int(len(train_y)),
            "binary": {
                "BENIGN": int((train_y == "BENIGN").sum()),
                "MALICIOUS": int((train_y == "MALICIOUS").sum()),
            },
            "raw_labels": train_attack_raw_counts,
        },
        "validation_natural_counts_before_overlap_removal": {
            "total": int(sum(val_natural_before_overlap_raw.values())),
            "raw_labels": val_natural_before_overlap_raw,
        },
        "validation_natural_counts_after_overlap_removal": {
            "total": int(len(val_y)),
            "binary": {
                "BENIGN": int((val_y == "BENIGN").sum()),
                "MALICIOUS": int((val_y == "MALICIOUS").sum()),
            },
            "malicious_rate": float((val_y == "MALICIOUS").mean()),
            "raw_labels": val_natural_after_overlap_raw,
        },
    }

    return {
        "train_x": train_x,
        "train_y": train_y,
        "train_raw_labels": train_raw_labels,
        "val_x": val_x,
        "val_y": val_y,
        "val_raw_labels": val_raw_labels,
        "seen_feature_sigs": train_all_feature_sigs | val_keep_sigs,
        "audit": audit_summary,
    }


def create_extratrees80_pipeline(
    n_estimators: int = 80,
    random_state: int = DEFAULT_SEED,
    n_jobs: int = -1,
) -> Pipeline:
    """Create the exact ExtraTrees-80 control architecture (binary target)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=28,
            min_samples_leaf=2,
            class_weight="balanced",
            max_features="sqrt",
            n_jobs=n_jobs,
            random_state=random_state,
        )),
    ])


def compute_binary_metrics(actual_malicious: np.ndarray, predicted_malicious: np.ndarray) -> dict:
    tp = int(np.sum(actual_malicious & predicted_malicious))
    fp = int(np.sum((~actual_malicious) & predicted_malicious))
    fn = int(np.sum(actual_malicious & (~predicted_malicious)))
    tn = int(np.sum((~actual_malicious) & (~predicted_malicious)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fpr),
    }


def sweep_thresholds(
    val_y: np.ndarray,
    malicious_proba: np.ndarray,
    thresholds: list[float] | None = None,
) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Sweep probability thresholds on Wednesday validation only."""
    if thresholds is None:
        thresholds = [round(i / 100.0, 2) for i in range(1, 100)]
    actual_mal = val_y == "MALICIOUS"
    rows = []
    for threshold in thresholds:
        pred_mal = malicious_proba >= threshold
        metrics = compute_binary_metrics(actual_mal, pred_mal)
        rows.append({"threshold": float(threshold), **metrics})
    sweep_df = pd.DataFrame(rows)

    def pick_best(max_fpr: float) -> dict:
        eligible = sweep_df[sweep_df["false_positive_rate"] <= max_fpr]
        if eligible.empty:
            return {
                "threshold": None,
                "max_fpr_budget": max_fpr,
                "constraint_satisfied": False,
                "note": f"No threshold achieved FPR <= {max_fpr:.2%}",
            }
        best = eligible.sort_values(
            ["f1", "recall", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
        return {
            "threshold": float(best["threshold"]),
            "max_fpr_budget": max_fpr,
            "constraint_satisfied": True,
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "f1": float(best["f1"]),
            "false_positive_rate": float(best["false_positive_rate"]),
            "true_positives": int(best["true_positives"]),
            "false_positives": int(best["false_positives"]),
            "false_negatives": int(best["false_negatives"]),
            "true_negatives": int(best["true_negatives"]),
        }

    primary = pick_best(0.01)
    secondary = pick_best(0.05)
    default_row = sweep_df.iloc[(sweep_df["threshold"] - 0.50).abs().argsort().iloc[0]]
    default_metrics = {
        "threshold": float(default_row["threshold"]),
        "precision": float(default_row["precision"]),
        "recall": float(default_row["recall"]),
        "f1": float(default_row["f1"]),
        "false_positive_rate": float(default_row["false_positive_rate"]),
        "true_positives": int(default_row["true_positives"]),
        "false_positives": int(default_row["false_positives"]),
        "false_negatives": int(default_row["false_negatives"]),
        "true_negatives": int(default_row["true_negatives"]),
    }
    return sweep_df, primary, secondary, default_metrics


def per_raw_label_breakdown(
    raw_labels: np.ndarray,
    predicted_malicious: np.ndarray,
) -> dict[str, dict]:
    breakdown: dict[str, dict] = {}
    for label in sorted(set(str(x) for x in raw_labels)):
        mask = raw_labels == label
        total = int(mask.sum())
        flagged = int(predicted_malicious[mask].sum())
        rate = flagged / total if total else 0.0
        breakdown[label] = {
            "support": total,
            "flagged_malicious": flagged,
            "flag_rate": float(rate),
        }
    return breakdown


def run_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    original_dir: Path = ORIGINAL_DIR,
    feature_columns_path: Path = BASELINE_FEATURES_PATH,
    benign_per_day: int = DEFAULT_BENIGN_PER_DAY,
    n_estimators: int = 80,
    random_state: int = DEFAULT_SEED,
    n_jobs: int = -1,
    verify_baseline: bool = True,
) -> dict:
    if verify_baseline:
        if not BASELINE_MODEL_PATH.exists():
            raise RuntimeError(f"Live baseline missing: {BASELINE_MODEL_PATH}")
        actual_baseline_sha = file_sha256(BASELINE_MODEL_PATH)
        if actual_baseline_sha != EXPECTED_BASELINE_SHA256:
            raise RuntimeError(
                f"Live baseline SHA-256 mismatch! Expected {EXPECTED_BASELINE_SHA256}, "
                f"got {actual_baseline_sha}"
            )
    else:
        actual_baseline_sha = "skipped"

    feature_columns = load_feature_columns(feature_columns_path)
    train_paths = [original_dir / name for name in TRAIN_FILES]
    validation_paths = [original_dir / name for name in VALIDATION_FILES]

    data = prepare_splits(
        train_paths=train_paths,
        validation_paths=validation_paths,
        feature_columns=feature_columns,
        benign_per_day=benign_per_day,
        random_state=random_state,
    )

    model = create_extratrees80_pipeline(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(data["train_x"], data["train_y"])

    val_proba = model.predict_proba(data["val_x"])
    malicious_index = list(model.classes_).index("MALICIOUS")
    malicious_scores = val_proba[:, malicious_index]

    actual_mal = (data["val_y"] == "MALICIOUS").astype(int)
    roc_auc = float(roc_auc_score(actual_mal, malicious_scores))
    pr_auc = float(average_precision_score(actual_mal, malicious_scores))

    sweep_df, primary, secondary, default_050 = sweep_thresholds(
        data["val_y"], malicious_scores
    )

    primary_breakdown = (
        per_raw_label_breakdown(
            data["val_raw_labels"], malicious_scores >= primary["threshold"]
        )
        if primary.get("constraint_satisfied")
        else {}
    )
    secondary_breakdown = (
        per_raw_label_breakdown(
            data["val_raw_labels"], malicious_scores >= secondary["threshold"]
        )
        if secondary.get("constraint_satisfied")
        else {}
    )
    primary_cm = (
        confusion_matrix(
            data["val_y"],
            np.where(malicious_scores >= primary["threshold"], "MALICIOUS", "BENIGN"),
            labels=["BENIGN", "MALICIOUS"],
        ).tolist()
        if primary.get("constraint_satisfied")
        else None
    )
    secondary_cm = (
        confusion_matrix(
            data["val_y"],
            np.where(malicious_scores >= secondary["threshold"], "MALICIOUS", "BENIGN"),
            labels=["BENIGN", "MALICIOUS"],
        ).tolist()
        if secondary.get("constraint_satisfied")
        else None
    )

    # Top 15 feature importances for diagnostic transparency
    importances = model.named_steps["classifier"].feature_importances_
    top_features = [
        {"feature": name, "importance": float(imp)}
        for name, imp in sorted(
            zip(feature_columns, importances), key=lambda item: item[1], reverse=True
        )[:15]
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    features_out_path = output_dir / "feature_columns.json"
    sweep_path = output_dir / "threshold_sweep.csv"
    sigs_path = output_dir / "seen_feature_signatures.txt"
    report_path = output_dir / "validation_report.json"
    lock_path = output_dir / "locked_config.json"

    dump(model, model_path)
    features_out_path.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    sweep_df.to_csv(sweep_path, index=False)
    sigs_path.write_text(
        "\n".join(sorted(data["seen_feature_sigs"])) + "\n", encoding="utf-8"
    )

    model_sha = file_sha256(model_path)
    features_sha = file_sha256(features_out_path)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    report = {
        "experiment_id": "raw78_binary_control",
        "created_at": timestamp,
        "git_commit": git_commit_sha(),
        "status": "validation_complete_test_unread",
        "test_evaluated": False,
        "live_model_modified": False,
        "baseline_model_sha256_verified": actual_baseline_sha,
        "model": {
            "algorithm": f"ExtraTrees-{n_estimators}-binary-raw78",
            "n_estimators": n_estimators,
            "max_depth": 28,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "max_features": "sqrt",
            "random_state": random_state,
            "feature_count": len(feature_columns),
            "feature_columns_sha256": features_sha,
            "model_sha256": model_sha,
            "classes": [str(c) for c in model.classes_],
        },
        "data_audit": data["audit"],
        "validation_metrics": {
            "split": "Wednesday-workingHours.pcap_ISCX.csv (natural, overlap-free)",
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "default_threshold_0_50": default_050,
            "primary_fpr_le_1pct": primary,
            "primary_confusion_matrix": primary_cm,
            "primary_per_raw_label": primary_breakdown,
            "secondary_fpr_le_5pct": secondary,
            "secondary_confusion_matrix": secondary_cm,
            "secondary_per_raw_label": secondary_breakdown,
        },
        "top_15_feature_importances": top_features,
        "reference_prior_validation_metrics": {
            "baseline_extratrees80_multiclass_wed": {
                "source": "model_comparison.json (balanced 10k/10k/11 Wed sample, overlaps not removed)",
                "precision": 0.8366013071895425,
                "recall": 0.01278593547098192,
                "f1": 0.025186934277843367,
                "false_positive_rate": 0.0025,
            },
            "binary_extratrees80_89feat_wed": {
                "source": "soc_model_improvements.json (balanced 60k/60k Wed sample, overlaps not removed)",
                "threshold": 0.05,
                "precision": 0.7198806415516599,
                "recall": 0.03216666666666667,
                "f1": 0.06158165951404733,
                "false_positive_rate": 0.012516666666666667,
            },
        },
        "limitations": [
            "Training (Mon-Tue) contains ONLY BENIGN and Brute Force; DoS, DDoS, Port Scan, Bot, Web Attack, Infiltration, and Heartbleed have ZERO training examples.",
            "Validation (Wed) contains ONLY BENIGN, DoS, and Heartbleed; Brute Force and all Thu-Fri attack families have ZERO validation examples.",
            "High or low Wednesday recall reflects cross-family transfer from Brute Force to DoS/Heartbleed, not supervised multi-attack detection.",
            "Destination Port and duplicate column Fwd Header Length.1 remain in the raw 78-feature control set to isolate baseline comparison.",
            "Thursday-Friday protected test data was NOT opened, read, or evaluated in this experiment.",
        ],
    }

    locked_config = {
        "experiment_id": "raw78_binary_control",
        "locked_at": timestamp,
        "git_commit": report["git_commit"],
        "status": "locked_awaiting_test_approval",
        "test_evaluated": False,
        "baseline_model_sha256": actual_baseline_sha,
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "feature_columns_path": str(features_out_path),
        "feature_columns_sha256": features_sha,
        "seen_feature_signatures_path": str(sigs_path),
        "primary_threshold_fpr_le_1pct": primary.get("threshold"),
        "secondary_threshold_fpr_le_5pct": secondary.get("threshold"),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lock_path.write_text(json.dumps(locked_config, indent=2), encoding="utf-8")

    # Re-verify live baseline was not touched
    if verify_baseline:
        post_sha = file_sha256(BASELINE_MODEL_PATH)
        if post_sha != EXPECTED_BASELINE_SHA256:
            raise RuntimeError(
                f"CRITICAL: Live baseline SHA-256 changed during run: {post_sha}"
            )

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated P0 raw-78 ExtraTrees-80 binary control (Wed validation only)."
    )
    parser.add_argument("--benign-per-day", type=int, default=DEFAULT_BENIGN_PER_DAY)
    parser.add_argument("--estimators", type=int, default=80)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_experiment(
        output_dir=args.output_dir,
        benign_per_day=args.benign_per_day,
        n_estimators=args.estimators,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
