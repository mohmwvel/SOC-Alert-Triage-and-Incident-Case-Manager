"""Read-only data audit for a controlled ExtraTrees-80 experiment.

This script writes only a new audit directory. It never loads or rewrites existing
models and never reads Thursday-Friday records for tuning or model selection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "testing-data" / "cic-ids2017"
ORIGINAL_DIR = DATA_DIR / "original"
AUDIT_DIR = DATA_DIR / "controlled_experiment_v1" / "data_audit"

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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_columns(chunk: pd.DataFrame) -> list[str]:
    excluded = {"Label", "Timestamp", "Source IP", "Destination IP"}
    columns = []
    for column in chunk.columns:
        if column in excluded:
            continue
        numeric = pd.to_numeric(chunk[column], errors="coerce")
        if numeric.notna().sum() > 0:
            columns.append(column)
    return columns


def audit_split(file_names: tuple[str, ...]) -> tuple[dict, set[str], pd.DataFrame]:
    rows = 0
    label_counts: dict[str, int] = {}
    binary_counts = {"BENIGN": 0, "MALICIOUS": 0}
    signatures: set[str] = set()
    within_duplicate_count = 0
    file_rows = []

    for file_name in file_names:
        path = ORIGINAL_DIR / file_name
        if not path.exists():
            raise RuntimeError(f"Missing audit file: {path}")
        file_row_count = 0
        file_label_counts: dict[str, int] = {}
        file_signatures = set()
        file_within_duplicates = 0

        for chunk in pd.read_csv(
            path, dtype=str, chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Label" not in chunk.columns:
                raise RuntimeError(f"{file_name} is missing Label")
            columns = feature_columns(chunk)
            features = chunk.reindex(columns=columns).apply(
                pd.to_numeric, errors="coerce"
            ).replace([float("inf"), float("-inf")], float("nan"))
            labels = chunk["Label"].fillna("").map(category_for_label)

            for index in chunk.index:
                values = [
                    "" if pd.isna(value) else format(float(value), ".15g")
                    for value in features.loc[index]
                ]
                signature = hashlib.sha256(
                    ("|".join(values) + "|" + labels.loc[index]).encode("utf-8")
                ).hexdigest()
                label = labels.loc[index]
                label_counts[label] = label_counts.get(label, 0) + 1
                file_label_counts[label] = file_label_counts.get(label, 0) + 1
                binary_label = "BENIGN" if label == "BENIGN" else "MALICIOUS"
                binary_counts[binary_label] += 1

                rows += 1
                file_row_count += 1
                if signature in signatures:
                    within_duplicate_count += 1
                else:
                    signatures.add(signature)
                if signature in file_signatures:
                    file_within_duplicates += 1
                else:
                    file_signatures.add(signature)

        file_rows.append({
            "file": file_name,
            "rows": file_row_count,
            "sha256": sha256(path),
            "class_counts": file_label_counts,
            "within_split_duplicate_signatures": file_within_duplicates,
        })

    summary = {
        "rows": rows,
        "class_counts": label_counts,
        "binary_counts": binary_counts,
        "exact_feature_plus_label_signatures": len(signatures),
        "within_split_duplicate_rows": within_duplicate_count,
        "file_details": file_rows,
    }
    return summary, signatures, pd.DataFrame(file_rows)


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    train_summary, train_signatures, train_files_df = audit_split(TRAIN_FILES)
    validation_summary, validation_signatures, validation_files_df = audit_split(VALIDATION_FILES)

    train_validation_overlap = len(train_signatures & validation_signatures)

    report = {
        "audit_status": "Thursday-Friday not read",
        "test_files": list(TEST_FILES),
        "train": train_summary,
        "validation": validation_summary,
        "train_validation_overlap": {
            "exact_feature_plus_label_signatures": train_validation_overlap,
        },
        "duplicate_audit_method": "78 original numeric CIC features plus category label; IP and timestamp excluded",
        "natural_validation_class_counts": validation_summary["class_counts"],
        "natural_validation_binary_counts": validation_summary["binary_counts"],
    }

    (AUDIT_DIR / "audit_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    train_files_df.to_csv(AUDIT_DIR / "training_file_hashes.csv", index=False)
    validation_files_df.to_csv(AUDIT_DIR / "validation_file_hashes.csv", index=False)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
