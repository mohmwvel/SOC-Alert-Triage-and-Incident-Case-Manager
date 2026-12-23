"""Download, adapt and test the official CIC-IDS2017 benchmark dataset.

The original CSV files are kept unchanged in testing-data/cic-ids2017/original/.
Only the derived SOC alert CSV is adapted to the existing project schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TESTING_DATA_DIR = BASE_DIR / "testing-data" / "cic-ids2017"
ARCHIVE_PATH = TESTING_DATA_DIR / "MachineLearningCSV.zip"
ORIGINAL_DIR = TESTING_DATA_DIR / "original"
ADAPTED_ALERTS_PATH = TESTING_DATA_DIR / "cic_ids2017_alerts.csv"
REPORT_PATH = TESTING_DATA_DIR / "cic_ids2017_report.json"
MANIFEST_PATH = TESTING_DATA_DIR / "import_manifest.json"
RUN_HISTORY_PATH = TESTING_DATA_DIR / "evaluation_runs.json"
MODEL_PATH = TESTING_DATA_DIR / "cic_feature_classifier.joblib"
MODEL_FEATURES_PATH = TESTING_DATA_DIR / "cic_feature_columns.json"

OFFICIAL_DATASET_PAGE = "https://www.unb.ca/cic/datasets/ids-2017.html"
OFFICIAL_DOWNLOAD_URL = (
    "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCSV.zip"
)

CATEGORY_RULES = {
    "DDoS": ("DDoS", "high"),
    "DoS": ("DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "high"),
    "Brute Force": ("FTP-Patator", "SSH-Patator", "high"),
    "Port Scan": ("PortScan", "high"),
    "Bot": ("Bot", "high"),
    "Web Attack": ("Web Attack - Brute Force", "Web Attack - XSS", "Web Attack - Sql Injection", "high"),
    "Infiltration": ("Infiltration", "high"),
    "Heartbleed": ("Heartbleed", "high"),
}

MITRE_BY_CATEGORY = {
    "DDoS": ("T1498", "Network Denial of Service"),
    "DoS": ("T1499", "Endpoint Denial of Service"),
    "Brute Force": ("T1110", "Brute Force"),
    "Port Scan": ("T1046", "Network Service Discovery"),
    "Bot": ("T1583", "Acquire Infrastructure"),
    "Web Attack": ("T1190", "Exploit Public-Facing Application"),
    "Infiltration": ("T1190", "Exploit Public-Facing Application"),
    "Heartbleed": ("T1190", "Exploit Public-Facing Application"),
}

TRAIN_CAPTURE_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
)
TEST_CAPTURE_FILES = (
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)


def _clean_label(value: object) -> str:
    return str(value).strip()


def category_for_label(label: str) -> str | None:
    """Return a supported SOC category, or None for unsupported attack labels."""
    normalised = label.strip()
    if normalised.lower() == "benign":
        return None
    if normalised.startswith("Web Attack"):
        return "Web Attack"
    for category, rule in CATEGORY_RULES.items():
        labels = rule[:-1]
        if label in labels:
            return category
    return None


def severity_for_label(label: str) -> str:
    category = category_for_label(label)
    if category in ("DDoS", "DoS", "Web Attack", "Infiltration", "Heartbleed"):
        return "high"
    if category in ("Brute Force", "Port Scan", "Bot"):
        return "medium"
    return "low"


def feature_columns_from(chunk: pd.DataFrame) -> list[str]:
    """Select numeric flow fields; never include Label, IP addresses or timestamps."""
    excluded = {"Label", "Timestamp", "Source IP", "Destination IP"}
    columns = []
    for column in chunk.columns:
        if column in excluded:
            continue
        sample = pd.to_numeric(chunk[column], errors="coerce")
        if sample.notna().sum() > 0:
            columns.append(column)
    return columns


def numeric_features(chunk: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    features = chunk.reindex(columns=feature_columns).apply(
        pd.to_numeric, errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))
    return features


def record_signature(features: pd.DataFrame, labels: pd.Series, index: object) -> str:
    """Hash numeric flow features plus Label for exact duplicate auditing."""
    values = features.loc[[index]].iloc[0]
    parts = []
    for value in values:
        if pd.isna(value):
            parts.append("")
        else:
            parts.append(format(float(value), ".15g"))
    label = str(labels.loc[index]).strip()
    return hashlib.sha256(("|".join(parts) + "|" + label).encode("utf-8")).hexdigest()


def collect_record_signatures(source_files: list[Path], feature_columns: list[str]) -> tuple[set[str], int]:
    signatures: set[str] = set()
    duplicate_count = 0
    record_count = 0
    for source_path in source_files:
        for chunk in pd.read_csv(
            source_path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            labels = chunk["Label"].fillna("").map(_clean_label)
            features = numeric_features(chunk, feature_columns)
            for index in chunk.index:
                record_count += 1
                signature = record_signature(features, labels, index)
                if signature in signatures:
                    duplicate_count += 1
                else:
                    signatures.add(signature)
    return signatures, duplicate_count


def train_feature_model(source_files: list[Path], force: bool = False) -> tuple[object, list[str], set[str], int]:
    from joblib import dump
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    model_metadata_path = TESTING_DATA_DIR / "cic_model_split.json"
    if MODEL_PATH.exists() and MODEL_FEATURES_PATH.exists() and model_metadata_path.exists() and not force:
        from joblib import load
        feature_columns = json.loads(MODEL_FEATURES_PATH.read_text(encoding="utf-8"))
        print("Loaded existing feature-based CIC classifier.")
        metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))
        return load(MODEL_PATH), feature_columns, set(), metadata.get("training_duplicate_count", 0)

    print("Training feature-based CIC classifier (ground truth used only for training)...")
    sample_frames: dict[str, list[pd.DataFrame]] = {}
    sample_targets: dict[str, list[pd.Series]] = {}
    sample_counts: dict[str, int] = {}
    sample_limits = {
        "BENIGN": 60_000,
        "DDoS": 15_000,
        "DoS": 15_000,
        "Brute Force": 15_000,
        "Port Scan": 15_000,
        "Bot": 15_000,
        "Web Attack": 15_000,
        "Infiltration": 15_000,
        "Heartbleed": 15_000,
        "Unsupported": 15_000,
    }
    feature_columns: list[str] | None = None
    training_signatures: set[str] = set()
    training_duplicate_count = 0
    training_record_count = 0

    for source_path in source_files:
        for chunk in pd.read_csv(
            source_path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Label" not in chunk.columns:
                raise RuntimeError(f"{source_path.name} is missing the Label column")
            if feature_columns is None:
                feature_columns = feature_columns_from(chunk)
            labels = chunk["Label"].fillna("").map(_clean_label)
            targets = labels.map(category_for_label).fillna("BENIGN")
            malicious_labels = labels.map(category_for_label)
            targets = labels.map(
                lambda label: category_for_label(label) or (
                    "BENIGN" if label.lower() == "benign" else "Unsupported"
                )
            )

            features = numeric_features(chunk, feature_columns)
            unique_positions = []
            for index in chunk.index:
                training_record_count += 1
                signature = record_signature(features, labels, index)
                if signature in training_signatures:
                    training_duplicate_count += 1
                    continue
                training_signatures.add(signature)
                unique_positions.append(index)
            if not unique_positions:
                continue
            features = features.loc[unique_positions]
            targets = targets.loc[unique_positions]
            for target_name in targets.unique():
                selected = targets.eq(target_name)
                remaining = sample_limits.get(target_name, 15_000) - sample_counts.get(target_name, 0)
                if remaining <= 0:
                    continue
                chosen = features.loc[selected].head(remaining)
                chosen_targets = targets.loc[selected].head(remaining)
                sample_frames.setdefault(target_name, []).append(chosen)
                sample_targets.setdefault(target_name, []).append(chosen_targets)
                sample_counts[target_name] = sample_counts.get(target_name, 0) + len(chosen)

    if feature_columns is None or not sample_frames:
        raise RuntimeError("Could not collect CIC training features")

    training_feature_parts = [
        pd.concat(parts, ignore_index=True)
        for parts in sample_frames.values()
    ]
    training_target_parts = [
        pd.concat(parts, ignore_index=True)
        for parts in sample_targets.values()
    ]
    training_features = pd.concat(training_feature_parts, ignore_index=True)
    training_targets = pd.concat(training_target_parts, ignore_index=True)
    training_features = training_features.loc[:, training_features.notna().any()]
    usable_columns = training_features.columns.tolist()

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=80,
            max_depth=28,
            min_samples_leaf=2,
            class_weight="balanced",
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        )),
    ])
    model.fit(training_features, training_targets)
    dump(model, MODEL_PATH)
    MODEL_FEATURES_PATH.write_text(
        json.dumps(usable_columns), encoding="utf-8"
    )
    (TESTING_DATA_DIR / "cic_model_split.json").write_text(
        json.dumps({
            "train_capture_files": list(TRAIN_CAPTURE_FILES),
            "test_capture_files": list(TEST_CAPTURE_FILES),
            "training_record_count": training_record_count,
            "training_duplicate_count": training_duplicate_count,
            "training_sample_count": len(training_features),
            "feature_count": len(usable_columns),
        }, indent=2),
        encoding="utf-8",
    )
    print(
        f"Trained feature-based classifier on {len(training_features):,} records "
        f"with {len(usable_columns)} numeric flow features."
    )
    return model, usable_columns, training_signatures, training_duplicate_count


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(force: bool = False) -> Path:
    TESTING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists() and ARCHIVE_PATH.stat().st_size > 1024 * 1024 and not force:
        print(f"Archive already exists: {ARCHIVE_PATH}")
        return ARCHIVE_PATH

    print(f"Downloading official CIC-IDS2017 archive from {OFFICIAL_DOWNLOAD_URL}")
    try:
        with urllib.request.urlopen(OFFICIAL_DOWNLOAD_URL, timeout=60) as response:
            with ARCHIVE_PATH.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
    except Exception as err:
        raise RuntimeError(
            f"Official dataset download failed: {err}. "
            f"Use the official page manually: {OFFICIAL_DATASET_PAGE}"
        ) from err

    with ARCHIVE_PATH.open("rb") as stream:
        signature = stream.read(4)
    if signature != b"PK\x03\x04":
        ARCHIVE_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            "The official server did not return a valid ZIP archive. "
            f"Download manually from {OFFICIAL_DATASET_PAGE}"
        )
    print(f"Downloaded archive: {ARCHIVE_PATH} ({ARCHIVE_PATH.stat().st_size:,} bytes)")
    return ARCHIVE_PATH


def extract_dataset(force: bool = False) -> list[Path]:
    if not ARCHIVE_PATH.exists():
        raise RuntimeError("Archive is missing. Run: python cic_ids2017.py download")

    if force:
        shutil.rmtree(ORIGINAL_DIR, ignore_errors=True)
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            target = (ORIGINAL_DIR / Path(member.filename).name).resolve()
            if ORIGINAL_DIR.resolve() not in target.parents:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
            if target.suffix.lower() == ".csv":
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted.append(target)
    if not extracted:
        raise RuntimeError("No CSV files were found in MachineLearningCSV.zip")

    print(f"Preserved {len(extracted)} original CSV files in {ORIGINAL_DIR}")
    return sorted(extracted)


def _normalise_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk.columns = [str(column).strip() for column in chunk.columns]
    return chunk


def import_and_test(force: bool = False) -> dict:
    source_files = sorted(ORIGINAL_DIR.glob("*.csv"))
    if not source_files:
        source_files = extract_dataset(force=True)

    train_files = [ORIGINAL_DIR / name for name in TRAIN_CAPTURE_FILES if (ORIGINAL_DIR / name).exists()]
    test_files = [ORIGINAL_DIR / name for name in TEST_CAPTURE_FILES if (ORIGINAL_DIR / name).exists()]
    if not train_files or not test_files:
        raise RuntimeError("Strict split requires Monday-Friday CIC capture CSV files")

    model, feature_columns, training_signatures, training_duplicate_count = train_feature_model(train_files, force=force)
    if not training_signatures:
        training_signatures, training_duplicate_count = collect_record_signatures(
            train_files, feature_columns
        )

    source_hashes = {path.name: sha256(path) for path in source_files}
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not force and manifest.get("source_hashes") == source_hashes and ADAPTED_ALERTS_PATH.exists():
        print("Duplicate import prevented: source files and adapted alerts are unchanged.")
        if REPORT_PATH.exists():
            print(f"Existing report: {REPORT_PATH}")
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    old_evaluation = None
    if REPORT_PATH.exists():
        try:
            old_evaluation = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old_evaluation = None

    report = {
        "dataset": "CIC-IDS2017",
        "source": OFFICIAL_DATASET_PAGE,
        "archive": str(ARCHIVE_PATH),
        "detector": "Feature-based ExtraTrees classifier; Label used only for training and evaluation",
        "model": str(MODEL_PATH),
        "feature_count": len(feature_columns),
        "label_not_used_at_inference": True,
        "evaluation_method": "Strict file-day split: train on Monday-Wednesday; test on Thursday-Friday",
        "train_capture_files": list(TRAIN_CAPTURE_FILES),
        "test_capture_files": list(TEST_CAPTURE_FILES),
        "training_duplicate_records_removed": training_duplicate_count,
        "test_duplicates_removed_against_training": 0,
        "test_duplicates_removed_within_test": 0,
        "total_records": 0,
        "benign_records": 0,
        "malicious_records": 0,
        "alerts_generated": 0,
        "alerts_by_category": {},
        "confusion_matrix": {
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "true_negatives": 0,
        },
        "detection_rate": 0.0,
        "false_positive_rate": 0.0,
        "per_category": {},
    }

    categories = list(CATEGORY_RULES)
    for category in categories:
        report["alerts_by_category"][category] = 0
        report["per_category"][category] = {
            "alerts_generated": 0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "true_negatives": 0,
            "detection_rate": 0.0,
            "false_positive_rate": 0.0,
        }

    row_number = 0
    ADAPTED_ALERTS_PATH.unlink(missing_ok=True)
    adapted_header_written = False
    adapted_alert_records = 0
    test_signatures: set[str] = set()
    test_duplicate_against_training = 0
    test_duplicate_within_test = 0
    multiclass_actual: list[str] = []
    multiclass_predicted: list[str] = []

    for source_path in test_files:
        print(f"Processing {source_path.name}...")
        chunk_index = 0
        try:
            chunks = pd.read_csv(
                source_path,
                dtype=str,
                chunksize=100_000,
                low_memory=False,
                encoding="utf-8",
            )
            for chunk in chunks:
                chunk_index += 1
                chunk = _normalise_columns(chunk)
                if "Label" not in chunk.columns:
                    raise ValueError(f"{source_path.name} is missing the Label column")

                labels = chunk["Label"].fillna("").map(_clean_label)
                benign_mask = labels.str.lower().eq("benign")
                features = numeric_features(chunk, feature_columns)
                keep_positions = []
                for index in chunk.index:
                    signature = record_signature(features, labels, index)
                    if signature in training_signatures:
                        test_duplicate_against_training += 1
                        continue
                    if signature in test_signatures:
                        test_duplicate_within_test += 1
                        continue
                    test_signatures.add(signature)
                    keep_positions.append(index)
                if not keep_positions:
                    continue
                chunk = chunk.loc[keep_positions]
                labels = labels.loc[keep_positions]
                benign_mask = labels.str.lower().eq("benign")
                features = features.loc[keep_positions]
                predicted_names = model.predict(features)
                predicted_categories = pd.Series(
                    [
                        None if name in ("BENIGN", "Unsupported") else str(name)
                        for name in predicted_names
                    ],
                    index=chunk.index,
                    dtype=object,
                )
                actual_categories = labels.map(category_for_label)
                multiclass_actual.extend([
                    "BENIGN" if label.lower() == "benign" else (
                        actual_category if actual_category is not None else "Unsupported"
                    )
                    for label, actual_category in zip(labels, actual_categories)
                ])
                multiclass_predicted.extend([
                    "BENIGN" if category is None else str(category)
                    for category in predicted_categories
                ])
                detected_mask = predicted_categories.notna()
                malicious_mask = ~benign_mask

                chunk_records = len(chunk)
                report["total_records"] += chunk_records
                report["benign_records"] += int(benign_mask.sum())
                report["malicious_records"] += int(malicious_mask.sum())
                report["alerts_generated"] += int(detected_mask.sum())
                report["confusion_matrix"]["true_positives"] += int((malicious_mask & detected_mask).sum())
                report["confusion_matrix"]["false_positives"] += int((benign_mask & detected_mask).sum())
                report["confusion_matrix"]["false_negatives"] += int((malicious_mask & ~detected_mask).sum())
                report["confusion_matrix"]["true_negatives"] += int((benign_mask & ~detected_mask).sum())

                for category in categories:
                    actual_category_mask = actual_categories.eq(category)
                    predicted_category_mask = predicted_categories.eq(category)
                    category_values = report["per_category"][category]
                    category_values["alerts_generated"] += int(predicted_category_mask.sum())
                    category_values["true_positives"] += int((actual_category_mask & predicted_category_mask).sum())
                    category_values["false_positives"] += int((~actual_category_mask & predicted_category_mask).sum())
                    category_values["false_negatives"] += int((actual_category_mask & ~predicted_category_mask).sum())
                    category_values["true_negatives"] += int((~actual_category_mask & ~predicted_category_mask).sum())

                for category in categories:
                    report["alerts_by_category"][category] += int(predicted_categories.eq(category).sum())

                detected = chunk.loc[detected_mask].copy()
                if not detected.empty:
                    detected_labels = labels.loc[detected_mask]
                    detected_categories = predicted_categories.loc[detected_mask]
                    chunk_start = row_number
                    first_row = row_number + 1
                    row_number += chunk_records
                    _ = chunk_start

                    timestamp = detected["Timestamp"].fillna("") if "Timestamp" in detected.columns else pd.Series("", index=detected.index)
                    timestamp = timestamp.astype(str).str.strip()
                    source_ip = detected["Source IP"].fillna("") if "Source IP" in detected.columns else pd.Series("unknown", index=detected.index)
                    source_ip = source_ip.astype(str).str.strip()
                    destination_ip = detected["Destination IP"].fillna("") if "Destination IP" in detected.columns else pd.Series("unknown", index=detected.index)
                    destination_ip = destination_ip.astype(str).str.strip()
                    destination_port = detected["Destination Port"].fillna("") if "Destination Port" in detected.columns else pd.Series("unknown", index=detected.index)
                    destination_port = destination_port.astype(str).str.strip()

                    sequential_ids = range(first_row, first_row + len(detected))
                    alert_ids = [
                        "CIC-" + hashlib.sha256(f"{source_path.name}:{record_number}".encode()).hexdigest()[:16]
                        for record_number in sequential_ids
                    ]
                    output = pd.DataFrame({
                        "alert_id": alert_ids,
                        "timestamp": timestamp.tolist(),
                        "source": "CIC-IDS2017",
                        "username": "unknown",
                        "host": [f"Port {value}" if value else "Unknown port" for value in destination_port.tolist()],
                        "source_ip": source_ip.tolist(),
                        "destination_port": destination_port.tolist(),
                        "event_type": detected_categories.tolist(),
                        "description": [
                            f"CIC-IDS2017 {category} ground-truth label: {label}; source={src_ip}; destination={dst_ip}"
                            for category, label, src_ip, dst_ip in zip(
                                detected_categories.tolist(),
                                detected_labels.tolist(),
                                source_ip.tolist(),
                                destination_ip.tolist(),
                            )
                        ],
                        "severity_hint": detected_labels.map(severity_for_label).tolist(),
                        "cic_original_label": detected_labels.tolist(),
                        "cic_source_file": source_path.name,
                        "mitre_technique_id": [
                            MITRE_BY_CATEGORY.get(str(category), ("N/A", "Unmapped"))[0]
                            for category in detected_categories.tolist()
                        ],
                        "mitre_technique_name": [
                            MITRE_BY_CATEGORY.get(str(category), ("N/A", "Unmapped"))[1]
                            for category in detected_categories.tolist()
                        ],
                    })
                    output.to_csv(ADAPTED_ALERTS_PATH, mode="a", header=not adapted_header_written, index=False)
                    adapted_header_written = True
                    adapted_alert_records += len(output)
                print(f"  chunk {chunk_index}: processed")
        except UnicodeDecodeError as err:
            raise RuntimeError(f"Could not decode {source_path.name} as UTF-8: {err}") from err
        except pd.errors.ParserError as err:
            raise RuntimeError(f"Could not parse {source_path.name}: {err}") from err

    if adapted_alert_records == 0:
        ADAPTED_ALERTS_PATH.unlink(missing_ok=True)

    matrix = report["confusion_matrix"]
    supported_total = matrix["true_positives"] + matrix["false_negatives"]
    benign_total = matrix["false_positives"] + matrix["true_negatives"]
    report["detection_rate"] = (
        matrix["true_positives"] / supported_total if supported_total else 0.0
    )
    report["false_positive_rate"] = (
        matrix["false_positives"] / benign_total if benign_total else 0.0
    )

    for category, values in report["per_category"].items():
        tp = values["true_positives"]
        fp = values["false_positives"]
        fn = values["false_negatives"]
        tn = values["true_negatives"]
        values["detection_rate"] = tp / (tp + fn) if tp + fn else 0.0
        values["false_positive_rate"] = fp / (fp + tn) if fp + tn else 0.0

    report["per_category"]["Unsupported"] = {
        "alerts_generated": 0,
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": matrix["false_negatives"],
        "true_negatives": 0,
        "detection_rate": 0.0,
        "false_positive_rate": 0.0,
    }

    from sklearn.metrics import (
        confusion_matrix,
        precision_recall_fscore_support,
    )

    multiclass_labels = sorted(set(multiclass_actual) | set(multiclass_predicted))
    matrix_mc = confusion_matrix(
        multiclass_actual,
        multiclass_predicted,
        labels=multiclass_labels,
    )
    report["multiclass_labels"] = multiclass_labels
    report["multiclass_confusion_matrix"] = matrix_mc.tolist()

    attack_metrics = {}
    precision_values, recall_values, f1_values, support_values = precision_recall_fscore_support(
        multiclass_actual,
        multiclass_predicted,
        labels=[category for category in categories if category in multiclass_labels],
        zero_division=0,
    )
    for category, precision, recall, f1, support in zip(
        [category for category in categories if category in multiclass_labels],
        precision_values,
        recall_values,
        f1_values,
        support_values,
    ):
        attack_metrics[category] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
    report["per_attack_metrics"] = attack_metrics

    tp = matrix["true_positives"]
    fp = matrix["false_positives"]
    fn = matrix["false_negatives"]
    tn = matrix["true_negatives"]
    report["binary_soc_metrics"] = {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn) else 0.0
        ),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }
    report["test_duplicates_removed_against_training"] = test_duplicate_against_training
    report["test_duplicates_removed_within_test"] = test_duplicate_within_test

    if old_evaluation:
        old_matrix = old_evaluation.get("confusion_matrix", {})
        report["old_evaluation_comparison"] = {
            "old_detector": old_evaluation.get("detector"),
            "old_total_records": old_evaluation.get("total_records"),
            "old_detection_rate": old_evaluation.get("detection_rate"),
            "old_false_positive_rate": old_evaluation.get("false_positive_rate"),
            "old_true_positives": old_matrix.get("true_positives"),
            "old_false_positives": old_matrix.get("false_positives"),
            "old_false_negatives": old_matrix.get("false_negatives"),
            "old_true_negatives": old_matrix.get("true_negatives"),
            "new_detection_rate": report["detection_rate"],
            "new_false_positive_rate": report["false_positive_rate"],
        }

    report["adapted_alert_records"] = adapted_alert_records
    report["source_files"] = sorted(source_hashes)
    report["run_timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["model_sha256"] = sha256(MODEL_PATH) if MODEL_PATH.exists() else ""
    MANIFEST_PATH.write_text(
        json.dumps({"source_hashes": source_hashes, "adapted_sha256": sha256(ADAPTED_ALERTS_PATH) if ADAPTED_ALERTS_PATH.exists() else ""}, indent=2),
        encoding="utf-8",
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    run_history = []
    if RUN_HISTORY_PATH.exists():
        try:
            existing_history = json.loads(RUN_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(existing_history, list):
                run_history = existing_history
        except json.JSONDecodeError:
            run_history = []
    summary = {
        "run_timestamp": report["run_timestamp"],
        "evaluation_method": report["evaluation_method"],
        "model_sha256": report["model_sha256"],
        "total_records": report["total_records"],
        "adapted_alert_records": adapted_alert_records,
        "binary_soc_metrics": report["binary_soc_metrics"],
        "duplicate_records_removed": {
            "training": training_duplicate_count,
            "test_against_training": test_duplicate_against_training,
            "test_within_test": test_duplicate_within_test,
        },
        "report_sha256": sha256(REPORT_PATH),
    }
    run_history.append(summary)
    RUN_HISTORY_PATH.write_text(json.dumps(run_history, indent=2), encoding="utf-8")
    print(f"Adapted alerts: {adapted_alert_records}")
    print(f"Report: {REPORT_PATH}")
    return report


def reset_dataset(include_archive: bool = False) -> None:
    if ORIGINAL_DIR.exists():
        shutil.rmtree(ORIGINAL_DIR)
    ADAPTED_ALERTS_PATH.unlink(missing_ok=True)
    REPORT_PATH.unlink(missing_ok=True)
    MANIFEST_PATH.unlink(missing_ok=True)
    MODEL_PATH.unlink(missing_ok=True)
    MODEL_FEATURES_PATH.unlink(missing_ok=True)
    (TESTING_DATA_DIR / "cic_model_split.json").unlink(missing_ok=True)
    RUN_HISTORY_PATH.unlink(missing_ok=True)
    (TESTING_DATA_DIR / "best_feature_classifier.joblib").unlink(missing_ok=True)
    (TESTING_DATA_DIR / "best_feature_columns.json").unlink(missing_ok=True)
    (TESTING_DATA_DIR / "best_feature_thresholds.json").unlink(missing_ok=True)
    (TESTING_DATA_DIR / "model_comparison.json").unlink(missing_ok=True)
    (TESTING_DATA_DIR / "model_comparison.csv").unlink(missing_ok=True)
    if include_archive:
        ARCHIVE_PATH.unlink(missing_ok=True)
    print("CIC-IDS2017 testing data reset.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIC-IDS2017 SOC testing integration")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="Download and validate the official ZIP")
    extract = subparsers.add_parser("extract", help="Extract original CSV files")
    extract.add_argument("--force", action="store_true")
    test = subparsers.add_parser("test", help="Adapt and evaluate the dataset")
    test.add_argument("--force", action="store_true")
    reset = subparsers.add_parser("reset", help="Reset testing data")
    reset.add_argument("--all", action="store_true", help="Also delete the downloaded ZIP")
    subparsers.add_parser("report", help="Print the saved test report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "download":
            download_dataset(force=getattr(args, "force", False))
        elif args.command == "extract":
            extract_dataset(force=args.force)
        elif args.command == "test":
            report = import_and_test(force=args.force)
            print(json.dumps(report, indent=2))
        elif args.command == "reset":
            reset_dataset(include_archive=args.all)
        elif args.command == "report":
            if not REPORT_PATH.exists():
                raise RuntimeError("No report exists. Run: python cic_ids2017.py test")
            print(REPORT_PATH.read_text(encoding="utf-8"))
        return 0
    except (RuntimeError, ValueError, json.JSONDecodeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
