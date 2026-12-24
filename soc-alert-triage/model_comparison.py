"""Cross-day CIC-IDS2017 model comparison and tuning.

Training: Monday-Tuesday
Validation: Wednesday
Test: Thursday-Friday

The test set is never used for feature selection or hyperparameter tuning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from dataset_manager.integrity import verify_json_hash_manifest


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "testing-data" / "cic-ids2017"
ORIGINAL_DIR = DATA_DIR / "original"
REPORT_PATH = DATA_DIR / "model_comparison.json"
CSV_PATH = DATA_DIR / "model_comparison.csv"
BEST_MODEL_PATH = DATA_DIR / "best_feature_classifier.joblib"
FEATURES_PATH = DATA_DIR / "best_feature_columns.json"
THRESHOLDS_PATH = DATA_DIR / "best_feature_thresholds.json"

TRAIN_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
)
VALIDATION_FILES = ("Wednesday-workingHours.pcap_ISCX.csv",)
TEST_FILES = (
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)

CATEGORY_RULES = {
    "DDoS": ("DDoS",),
    "DoS": ("DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"),
    "Brute Force": ("FTP-Patator", "SSH-Patator"),
    "Port Scan": ("PortScan",),
    "Bot": ("Bot",),
    "Web Attack": ("Web Attack",),
    "Infiltration": ("Infiltration",),
    "Heartbleed": ("Heartbleed",),
}


def category_for_label(label: str) -> str:
    normalised = str(label).strip()
    if normalised.lower() == "benign":
        return "BENIGN"
    if normalised.startswith("Web Attack"):
        return "Web Attack"
    for category, labels in CATEGORY_RULES.items():
        if normalised in labels:
            return category
    return "Unsupported"


def feature_columns_from(chunk: pd.DataFrame) -> list[str]:
    excluded = {"Label", "Timestamp", "Source IP", "Destination IP"}
    columns = []
    for column in chunk.columns:
        if column in excluded:
            continue
        numeric = pd.to_numeric(chunk[column], errors="coerce")
        if numeric.notna().sum() > 0:
            columns.append(column)
    return columns


def numeric_features(chunk: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return chunk.reindex(columns=feature_columns).apply(
        pd.to_numeric, errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))


def load_split(
    file_names: tuple[str, ...],
    feature_columns: list[str],
    per_class_limit: int,
) -> tuple[pd.DataFrame, pd.Series, set[str], int]:
    frames: dict[str, list[pd.DataFrame]] = {}
    targets: dict[str, list[pd.Series]] = {}
    counts: dict[str, int] = {}
    signatures: set[str] = set()
    duplicate_count = 0

    for file_name in file_names:
        path = ORIGINAL_DIR / file_name
        if not path.exists():
            raise RuntimeError(f"Missing CIC capture file: {path}")
        for chunk in pd.read_csv(
            path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Label" not in chunk.columns:
                raise RuntimeError(f"{file_name} is missing Label")
            labels = chunk["Label"].fillna("").map(category_for_label)
            features = numeric_features(chunk, feature_columns)

            unique_positions = []
            for index in chunk.index:
                signature_values = [
                    "" if pd.isna(value) else format(float(value), ".15g")
                    for value in features.loc[index]
                ]
                signature = hashlib.sha256(
                    ("|".join(signature_values) + "|" + labels.loc[index]).encode("utf-8")
                ).hexdigest()
                if signature in signatures:
                    duplicate_count += 1
                    continue
                signatures.add(signature)
                unique_positions.append(index)
            if not unique_positions:
                continue

            features = features.loc[unique_positions]
            labels = labels.loc[unique_positions]
            for target_name in labels.unique():
                remaining = per_class_limit - counts.get(target_name, 0)
                if remaining <= 0:
                    continue
                selected = labels.eq(target_name)
                chosen = features.loc[selected].head(remaining)
                chosen_targets = labels.loc[selected].head(remaining)
                frames.setdefault(target_name, []).append(chosen)
                targets.setdefault(target_name, []).append(chosen_targets)
                counts[target_name] = counts.get(target_name, 0) + len(chosen)

    if not frames:
        raise RuntimeError("No records loaded")
    features = pd.concat(
        [pd.concat(parts, ignore_index=True) for parts in frames.values()],
        ignore_index=True,
    )
    y = pd.concat(
        [pd.concat(parts, ignore_index=True) for parts in targets.values()],
        ignore_index=True,
    )
    return features, y, signatures, duplicate_count


def load_full_test(
    feature_columns: list[str],
    forbidden_signatures: set[str],
) -> tuple[pd.DataFrame, pd.Series, int, int]:
    frames = []
    targets = []
    test_signatures: set[str] = set()
    duplicate_against_forbidden = 0
    duplicate_within_test = 0

    for file_name in TEST_FILES:
        path = ORIGINAL_DIR / file_name
        for chunk in pd.read_csv(
            path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            labels = chunk["Label"].fillna("").map(category_for_label)
            features = numeric_features(chunk, feature_columns)
            keep = []
            for index in chunk.index:
                signature_values = [
                    "" if pd.isna(value) else format(float(value), ".15g")
                    for value in features.loc[index]
                ]
                signature = hashlib.sha256(
                    ("|".join(signature_values) + "|" + labels.loc[index]).encode("utf-8")
                ).hexdigest()
                if signature in forbidden_signatures:
                    duplicate_against_forbidden += 1
                    continue
                if signature in test_signatures:
                    duplicate_within_test += 1
                    continue
                test_signatures.add(signature)
                keep.append(index)
            if keep:
                frames.append(features.loc[keep])
                targets.append(labels.loc[keep])

    if not frames:
        raise RuntimeError("No unseen test records remain")
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(targets, ignore_index=True),
        duplicate_against_forbidden,
        duplicate_within_test,
    )


def binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    actual_malicious = y_true.ne("BENIGN")
    predicted_malicious = y_pred.ne("BENIGN")
    tp = int((actual_malicious & predicted_malicious).sum())
    fp = int((~actual_malicious & predicted_malicious).sum())
    fn = int((actual_malicious & ~predicted_malicious).sum())
    tn = int((~actual_malicious & ~predicted_malicious).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
    }


def attack_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    labels = [
        "DDoS", "DoS", "Brute Force", "Port Scan", "Bot",
        "Web Attack", "Infiltration", "Heartbleed",
    ]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        label: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }
        for label, p, r, f, s in zip(labels, precision, recall, f1, support)
    }


def candidate_models() -> dict[str, Pipeline]:
    models = {
        "ExtraTrees-40": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=40, max_depth=28, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=42,
            )),
        ]),
        "ExtraTrees-80": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=80, max_depth=28, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=42,
            )),
        ]),
        "RandomForest-80": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=80, max_depth=28, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1, random_state=42,
            )),
        ]),
        "HistGradientBoosting-100": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.1, max_depth=12,
                l2_regularization=1.0, random_state=42,
            )),
        ]),
    }
    return models


def tune_category_threshold(
    model,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    category: str,
) -> float:
    """Tune a single attack probability threshold using Wednesday validation only."""
    probabilities = model.predict_proba(validation_x)
    classes = list(model.classes_)
    if category not in classes:
        return 1.0
    category_index = classes.index(category)
    category_probability = probabilities[:, category_index]
    actual = validation_y.eq(category)
    best_threshold = 1.0
    best_f1 = -1.0
    for threshold_index in range(5, 96):
        threshold = threshold_index / 100.0
        predicted = category_probability >= threshold
        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold


def apply_category_thresholds(
    model,
    features: pd.DataFrame,
    base_predictions: pd.Series,
    thresholds: dict[str, float],
) -> pd.Series:
    """Apply validation-tuned DDoS/PortScan thresholds without Label input."""
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    adjusted = base_predictions.copy()
    for category, threshold in thresholds.items():
        if category not in classes:
            continue
        category_index = classes.index(category)
        category_mask = probabilities[:, category_index] >= threshold
        for position in adjusted.index[category_mask]:
            adjusted.loc[position] = category
    return adjusted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-limit", type=int, default=0)
    args = parser.parse_args()

    source_files = (*TRAIN_FILES, *VALIDATION_FILES, *TEST_FILES)
    verify_json_hash_manifest(
        {name: ORIGINAL_DIR / name for name in source_files},
        DATA_DIR / "import_manifest.json",
        context="CIC-IDS2017 model comparison",
    )

    probe_path = ORIGINAL_DIR / "Monday-WorkingHours.pcap_ISCX.csv"
    probe = pd.read_csv(probe_path, nrows=5, dtype=str)
    probe.columns = [str(column).strip() for column in probe.columns]
    feature_columns = feature_columns_from(probe)

    train_x, train_y, train_signatures, train_duplicates = load_split(
        TRAIN_FILES, feature_columns, per_class_limit=10_000
    )
    validate_x, validate_y, validate_signatures, validate_duplicates = load_split(
        VALIDATION_FILES, feature_columns, per_class_limit=10_000
    )
    test_x, test_y, test_against_train, test_within_test = load_full_test(
        feature_columns, train_signatures | validate_signatures
    )
    if args.test_limit > 0:
        test_x = test_x.head(args.test_limit)
        test_y = test_y.head(args.test_limit)

    # Imputation and imputer statistics are fitted inside each pipeline on training only.
    comparison_rows = []
    predictions_by_model = {}
    for name, model in candidate_models().items():
        print(f"Training {name}...")
        model.fit(train_x, train_y)
        thresholds = {
            "DDoS": tune_category_threshold(model, validate_x, validate_y, "DDoS"),
            "Port Scan": tune_category_threshold(model, validate_x, validate_y, "Port Scan"),
        }
        validation_base = pd.Series(model.predict(validate_x), index=validate_y.index)
        test_base = pd.Series(model.predict(test_x), index=test_y.index)
        validation_predictions = apply_category_thresholds(
            model, validate_x, validation_base, thresholds
        )
        test_predictions = apply_category_thresholds(
            model, test_x, test_base, thresholds
        )
        validation_metrics = binary_metrics(validate_y, validation_predictions)
        test_metrics = binary_metrics(test_y, test_predictions)
        predictions_by_model[name] = test_predictions
        comparison_rows.append({
            "model": name,
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
            "validation_fpr": validation_metrics["false_positive_rate"],
            "validation_thresholds": thresholds,
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_fpr": test_metrics["false_positive_rate"],
            "test_true_positives": test_metrics["true_positives"],
            "test_false_positives": test_metrics["false_positives"],
            "test_false_negatives": test_metrics["false_negatives"],
            "test_true_negatives": test_metrics["true_negatives"],
        })

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["validation_recall", "validation_f1"], ascending=False
    )
    CSV_PATH.write_text(comparison.to_csv(index=False), encoding="utf-8")

    best_name = comparison.iloc[0]["model"]
    best_model = candidate_models()[best_name]
    best_model.fit(train_x, train_y)
    dump(best_model, BEST_MODEL_PATH)
    FEATURES_PATH.write_text(json.dumps(feature_columns), encoding="utf-8")

    best_thresholds = {
        "DDoS": tune_category_threshold(best_model, validate_x, validate_y, "DDoS"),
        "Port Scan": tune_category_threshold(best_model, validate_x, validate_y, "Port Scan"),
    }
    THRESHOLDS_PATH.write_text(json.dumps(best_thresholds, indent=2), encoding="utf-8")
    best_base_predictions = pd.Series(best_model.predict(test_x), index=test_y.index)
    best_predictions = apply_category_thresholds(
        best_model, test_x, best_base_predictions, best_thresholds
    )
    labels = sorted(set(test_y.astype(str)) | set(best_predictions.astype(str)))
    matrix = confusion_matrix(test_y, best_predictions, labels=labels)
    report = {
        "method": "Train: Monday-Tuesday; validate: Wednesday; test: Thursday-Friday",
        "training_only_tuning": True,
        "test_used_for_tuning": False,
        "feature_rule": "78 numeric CIC flow fields; Label/IP/timestamp excluded",
        "feature_count": len(feature_columns),
        "training_duplicate_records_removed": train_duplicates,
        "validation_duplicate_records_removed": validate_duplicates,
        "test_duplicate_records_against_training_or_validation": test_against_train,
        "test_duplicate_records_within_test": test_within_test,
        "training_records": len(train_x),
        "validation_records": len(validate_x),
        "test_records": len(test_x),
        "model_comparison": comparison_rows,
        "selected_model": best_name,
        "validation_tuned_category_thresholds": best_thresholds,
        "selected_binary_metrics": binary_metrics(test_y, best_predictions),
        "selected_per_attack_metrics": attack_metrics(test_y, best_predictions),
        "selected_multiclass_labels": labels,
        "selected_multiclass_confusion_matrix": matrix.tolist(),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"Selected model: {best_name}")
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
