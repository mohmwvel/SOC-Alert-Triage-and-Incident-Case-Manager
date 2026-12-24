"""Leaked-safe staged CIC-IDS2017 model improvement experiments.

Training: Monday-Tuesday
Validation: Wednesday
Test: Thursday-Friday

Thursday-Friday is never read for tuning or model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from dataset_manager.integrity import verify_json_hash_manifest


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "testing-data" / "cic-ids2017"
ORIGINAL_DIR = DATA_DIR / "original"
REPORT_PATH = DATA_DIR / "soc_model_improvements.json"
BASELINE_PATH = DATA_DIR / "baseline_extratrees80.json"
BINARY_MODEL_PATH = DATA_DIR / "binary_malicious_detector.joblib"
BINARY_FEATURES_PATH = DATA_DIR / "binary_feature_columns.json"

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
ATTACK_LABELS = (
    "DDoS", "DoS", "Brute Force", "Port Scan", "Bot",
    "Web Attack", "Infiltration", "Heartbleed",
)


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


def numeric_features(chunk: pd.DataFrame) -> pd.DataFrame:
    features = chunk.apply(pd.to_numeric, errors="coerce")
    features = features.replace([float("inf"), float("-inf")], float("nan"))
    return features


def engineer_features(chunk: pd.DataFrame) -> pd.DataFrame:
    """Add justified ratios and stable flow-derived fields."""
    out = numeric_features(chunk)

    def ratio(numerator: str, denominator: str, name: str) -> None:
        if numerator in out.columns and denominator in out.columns:
            out[name] = out[numerator] / (out[denominator].abs() + 1.0)

    ratio("Total Fwd Packets", "Total Backward Packets", "Fwd_Back_Packet_Ratio")
    ratio("Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd_Back_Byte_Ratio")
    ratio("Fwd Packet Length Mean", "Bwd Packet Length Mean", "Fwd_Back_Packet_Mean_Ratio")
    ratio("Flow IAT Mean", "Flow Duration", "IAT_Duration_Ratio")
    ratio("Active Mean", "Idle Mean", "Active_Idle_Ratio")

    if "Flow Duration" in out.columns:
        out["Log_Flow_Duration"] = out["Flow Duration"].clip(lower=0).apply(
            lambda value: 0.0 if pd.isna(value) else __import__("math").log1p(value)
        )
    if "Flow Bytes/s" in out.columns:
        out["Log_Flow_Bytes_Per_Second"] = out["Flow Bytes/s"].clip(lower=0).apply(
            lambda value: 0.0 if pd.isna(value) else __import__("math").log1p(value)
        )
    if "Flow Packets/s" in out.columns:
        out["Log_Flow_Packets_Per_Second"] = out["Flow Packets/s"].clip(lower=0).apply(
            lambda value: 0.0 if pd.isna(value) else __import__("math").log1p(value)
        )

    flag_columns = [
        "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
        "PSH Flag Count", "FIN Flag Count", "URG Flag Count",
    ]
    present_flags = [column for column in flag_columns if column in out.columns]
    if present_flags:
        out["TCP_Control_Flag_Sum"] = out[present_flags].fillna(0).sum(axis=1)
    if "Destination Port" in out.columns:
        out["Destination_Port_Well_Known"] = out["Destination Port"].between(0, 1023).astype(float)
        out["Destination_Port_Registered"] = out["Destination Port"].between(1024, 49151).astype(float)

    return out.replace([float("inf"), float("-inf")], float("nan"))


def feature_columns_from(chunk: pd.DataFrame) -> list[str]:
    excluded = {"Label", "Timestamp", "Source IP", "Destination IP"}
    original = [
        column for column in chunk.columns
        if column not in excluded
    ]
    engineered = engineer_features(chunk[original])
    return engineered.columns.tolist()


def record_signature(features: pd.DataFrame, label: str, index: object) -> str:
    values = []
    for value in features.loc[index]:
        values.append("" if pd.isna(value) else format(float(value), ".15g"))
    return hashlib.sha256(("|".join(values) + "|" + label).encode("utf-8")).hexdigest()


def load_split(
    file_names: tuple[str, ...],
    feature_columns: list[str],
    per_class_limit: int,
    binary: bool,
) -> tuple[pd.DataFrame, pd.Series, set[str], int]:
    signature_set: set[str] = set()
    duplicate_count = 0
    frame_parts: dict[str, list[pd.DataFrame]] = {}
    target_parts: dict[str, list[pd.Series]] = {}
    counts: dict[str, int] = {}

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
            original_columns = [
                column for column in chunk.columns
                if column not in {"Label", "Timestamp", "Source IP", "Destination IP"}
            ]
            features = engineer_features(chunk[original_columns]).reindex(columns=feature_columns)
            multiclass = chunk["Label"].fillna("").map(category_for_label)
            targets = multiclass.map(
                lambda value: "BENIGN" if value == "BENIGN" else "MALICIOUS"
            ) if binary else multiclass

            keep_positions = []
            for index in chunk.index:
                signature = record_signature(features, str(targets.loc[index]), index)
                if signature in signature_set:
                    duplicate_count += 1
                    continue
                signature_set.add(signature)
                keep_positions.append(index)
            if not keep_positions:
                continue

            features = features.loc[keep_positions]
            targets = targets.loc[keep_positions]
            for target_name in targets.unique():
                remaining = per_class_limit - counts.get(target_name, 0)
                if remaining <= 0:
                    continue
                selected = targets.eq(target_name)
                selected_features = features.loc[selected].head(remaining)
                selected_targets = targets.loc[selected].head(remaining)
                frame_parts.setdefault(target_name, []).append(selected_features)
                target_parts.setdefault(target_name, []).append(selected_targets)
                counts[target_name] = counts.get(target_name, 0) + len(selected_features)

    if not frame_parts:
        raise RuntimeError("No records loaded")
    features = pd.concat(
        [pd.concat(parts, ignore_index=True) for parts in frame_parts.values()],
        ignore_index=True,
    )
    y = pd.concat(
        [pd.concat(parts, ignore_index=True) for parts in target_parts.values()],
        ignore_index=True,
    )
    return features, y, signature_set, duplicate_count


def load_test(
    feature_columns: list[str],
    forbidden_signatures: set[str],
    binary: bool,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, int, int]:
    frames = []
    targets = []
    multiclass_targets = []
    test_signatures: set[str] = set()
    duplicate_against_train = 0
    duplicate_within_test = 0

    for file_name in TEST_FILES:
        path = ORIGINAL_DIR / file_name
        for chunk in pd.read_csv(
            path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            original_columns = [
                column for column in chunk.columns
                if column not in {"Label", "Timestamp", "Source IP", "Destination IP"}
            ]
            features = engineer_features(chunk[original_columns]).reindex(columns=feature_columns)
            multiclass = chunk["Label"].fillna("").map(category_for_label)
            binary_targets = multiclass.map(
                lambda value: "BENIGN" if value == "BENIGN" else "MALICIOUS"
            )
            targets_for_chunk = binary_targets if binary else multiclass
            keep = []
            for index in chunk.index:
                signature = record_signature(features, str(targets_for_chunk.loc[index]), index)
                if signature in forbidden_signatures:
                    duplicate_against_train += 1
                    continue
                if signature in test_signatures:
                    duplicate_within_test += 1
                    continue
                test_signatures.add(signature)
                keep.append(index)
            if keep:
                frames.append(features.loc[keep])
                targets.append(targets_for_chunk.loc[keep])
                multiclass_targets.append(multiclass.loc[keep])

    if not frames:
        raise RuntimeError("No unseen test records remain")
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(targets, ignore_index=True),
        pd.concat(multiclass_targets, ignore_index=True),
        duplicate_against_train,
        duplicate_within_test,
    )


def binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    actual = y_true.eq("MALICIOUS")
    predicted = y_pred.eq("MALICIOUS")
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())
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


def tune_binary_threshold(
    model,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
) -> dict:
    probabilities = model.predict_proba(validation_x)
    malicious_index = list(model.classes_).index("MALICIOUS")
    actual = validation_y.eq("MALICIOUS")
    best = {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_positive_rate": 1.0}
    for threshold in [value / 100 for value in range(5, 96)]:
        predicted = probabilities[:, malicious_index] >= threshold
        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        tn = int((~actual & ~predicted).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        if fpr <= 0.05 and f1 > best["f1"]:
            best = {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
            }
    return best


def per_class_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    labels = [label for label in ATTACK_LABELS if label in set(y_true)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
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


def create_extra_trees(samples_leaf: int = 2) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=80,
            max_depth=28,
            min_samples_leaf=samples_leaf,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )),
    ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-limit", type=int, default=0)
    args = parser.parse_args()

    source_files = (*TRAIN_FILES, *VALIDATION_FILES, *TEST_FILES)
    verify_json_hash_manifest(
        {name: ORIGINAL_DIR / name for name in source_files},
        DATA_DIR / "import_manifest.json",
        context="CIC-IDS2017 model improvement",
    )

    probe_path = ORIGINAL_DIR / "Monday-WorkingHours.pcap_ISCX.csv"
    probe = pd.read_csv(probe_path, nrows=5, dtype=str)
    probe.columns = [str(column).strip() for column in probe.columns]
    original_columns = [
        column for column in probe.columns
        if column not in {"Label", "Timestamp", "Source IP", "Destination IP"}
    ]
    feature_columns = feature_columns_from(probe[original_columns])

    train_x, train_y, train_signatures, train_duplicates = load_split(
        TRAIN_FILES, feature_columns, per_class_limit=60_000, binary=True
    )
    validate_x, validate_y, validate_signatures, validate_duplicates = load_split(
        VALIDATION_FILES, feature_columns, per_class_limit=60_000, binary=True
    )
    test_x, test_y, test_multiclass, test_against_train, test_within_test = load_test(
        feature_columns,
        train_signatures | validate_signatures,
        binary=True,
    )
    if args.test_limit > 0:
        test_x = test_x.head(args.test_limit)
        test_y = test_y.head(args.test_limit)
        test_multiclass = test_multiclass.head(args.test_limit)

    baseline = {
        "model": "ExtraTrees-80",
        "scope": "original multiclass comparison",
        "precision": 0.9773440915775666,
        "recall": 0.11028089358514938,
        "f1": 0.19819768988336572,
        "false_positive_rate": 0.000738288414311915,
        "true_positives": 24589,
        "false_positives": 570,
        "false_negatives": 198378,
        "true_negatives": 771486,
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    binary_model = create_extra_trees()
    binary_model.fit(train_x, train_y)
    threshold = tune_binary_threshold(binary_model, validate_x, validate_y)

    binary_probabilities = binary_model.predict_proba(test_x)
    malicious_index = list(binary_model.classes_).index("MALICIOUS")
    binary_predictions = pd.Series(
        [
            "MALICIOUS" if probability >= threshold["threshold"] else "BENIGN"
            for probability in binary_probabilities[:, malicious_index]
        ],
        index=test_y.index,
    )
    binary_confusion = confusion_matrix(
        test_y,
        binary_predictions,
        labels=["BENIGN", "MALICIOUS"],
    )
    binary_metric_values = binary_metrics(test_y, binary_predictions)

    # Train a second-stage multiclass model only on malicious training records.
    malicious_mask_train = train_y.eq("MALICIOUS")
    stage2_targets = []
    stage2_features = []
    stage2_targets_frame = []

    experiment = {
        "method": "Train Monday-Tuesday; validate Wednesday; test Thursday-Friday",
        "test_used_for_tuning": False,
        "baseline": baseline,
        "binary_detector": {
            "threshold": threshold,
            "binary_metrics": binary_metric_values,
            "binary_confusion_matrix": binary_confusion.tolist(),
            "binary_labels": ["BENIGN", "MALICIOUS"],
        },
        "feature_engineering": {
            "ratios": [
                "Fwd_Back_Packet_Ratio",
                "Fwd_Back_Byte_Ratio",
                "Fwd_Back_Packet_Mean_Ratio",
                "IAT_Duration_Ratio",
                "Active_Idle_Ratio",
            ],
            "log_transforms": [
                "Log_Flow_Duration",
                "Log_Flow_Bytes_Per_Second",
                "Log_Flow_Packets_Per_Second",
            ],
            "derived_flags": ["TCP_Control_Flag_Sum"],
            "port_fields": [
                "Destination_Port_Well_Known",
                "Destination_Port_Registered",
            ],
            "feature_count": len(feature_columns),
        },
        "duplicate_audit": {
            "training": train_duplicates,
            "validation": validate_duplicates,
            "test_against_training_or_validation": test_against_train,
            "test_within_test": test_within_test,
        },
        "training_records": len(train_x),
        "validation_records": len(validate_x),
        "test_records": len(test_x),
        "weak_class_analysis": {},
        "stacking_experiment": {
            "status": "not_run",
            "reason": "Run only if the binary validation F1 exceeds the baseline and a Wednesday improvement is demonstrated.",
        },
        "failed_experiments": [],
    }

    # Binary false negatives/positives are summarized without optimizing on test.
    miss_mask = test_y.eq("MALICIOUS") & binary_predictions.eq("BENIGN")
    false_positive_mask = test_y.eq("BENIGN") & binary_predictions.eq("MALICIOUS")
    weak = {}
    for attack in ATTACK_LABELS:
        support = int(test_multiclass.eq(attack).sum())
        caught = int((test_multiclass.eq(attack) & binary_predictions.eq("MALICIOUS")).sum())
        weak[attack] = {
            "support": support,
            "caught_as_malicious": caught,
            "missed_as_benign": int(
                (test_multiclass.eq(attack) & binary_predictions.eq("BENIGN")).sum()
            ),
            "binary_recall": caught / support if support else 0.0,
        }
    experiment["weak_class_analysis"] = weak

    dump(binary_model, BINARY_MODEL_PATH)
    BINARY_FEATURES_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(experiment, indent=2), encoding="utf-8")

    print(json.dumps(experiment, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
