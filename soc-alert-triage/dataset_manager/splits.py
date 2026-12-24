"""Leakage-free file splits and chunked loaders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from dataset_manager.errors import DatasetManagerError, LeakageError
from dataset_manager.features import normalise_name
from dataset_manager.registry import SourceSpec


def role_for_filename(file_name: str, spec: SourceSpec) -> str:
    if file_name in spec.protected_test_files or file_name in spec.test_files:
        return "test"
    if file_name in spec.validation_files:
        return "validation"
    if file_name in spec.train_files:
        return "train"
    lowered = file_name.replace("\\", "/").lower()
    if spec.source_id == "cic-ids2017" and ("thursday" in lowered or "friday" in lowered):
        return "test"
    if spec.source_id == "cic-ddos2019":
        day_parts = {
            part.removeprefix("csv-")
            for part in lowered.split("/")
        }
        if "01-12" in day_parts:
            return "test"
        if "03-11" in day_parts:
            return "train"
    return "unassigned"


def enforce_role(spec: SourceSpec, file_name: str, role: str) -> None:
    """Fail closed when a protected later-day capture would be used to fit or tune."""
    if role not in {"train", "validation"}:
        return
    lowered = file_name.lower()
    if spec.source_id == "cic-ids2017" and ("thursday" in lowered or "friday" in lowered):
        raise LeakageError(f"{file_name} is a protected CIC-IDS2017 test day")
    if spec.source_id == "cic-ddos2019":
        day_parts = {
            part.removeprefix("csv-")
            for part in lowered.replace("\\", "/").split("/")
        }
        if "01-12" in day_parts:
            raise LeakageError(f"{file_name} is the later CIC-DDoS2019 test day")
    if file_name in spec.protected_test_files or file_name in spec.test_files:
        raise LeakageError(f"{file_name} is in the protected test set")


def record_signature(values, label: str) -> str:
    """Hash numeric feature values plus the raw label."""
    parts = []
    for value in values:
        if pd.isna(value):
            parts.append("")
        else:
            parts.append(format(float(value), ".15g"))
    payload = "|".join(parts) + "|" + str(label).strip()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_split_policy(connection, dataset_id: str, spec: SourceSpec) -> dict:
    files = connection.execute(
        "SELECT relative_name, role FROM dataset_files WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchall()
    grouped = {"train": [], "validation": [], "test": []}
    for file_row in files:
        role = role_for_filename(file_row["relative_name"], spec)
        enforce_role(spec, file_row["relative_name"], role)
        connection.execute(
            "UPDATE dataset_files SET role = ? WHERE dataset_id = ? AND relative_name = ?",
            (role, dataset_id, file_row["relative_name"]),
        )
        if role in grouped:
            grouped[role].append(file_row["relative_name"])
    protected_names = set(spec.protected_test_files)
    leaked = protected_names.intersection(grouped["train"] + grouped["validation"])
    if leaked:
        raise LeakageError("Protected test files entered training or validation: " + ", ".join(sorted(leaked)))
    protected_ok = 1
    from dataset_manager.catalog import utc_now

    connection.execute(
        """
        INSERT INTO split_policies (
            dataset_id, train_files_json, validation_files_json, test_files_json,
            protected_test_excluded, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_id) DO UPDATE SET
            train_files_json = excluded.train_files_json,
            validation_files_json = excluded.validation_files_json,
            test_files_json = excluded.test_files_json,
            protected_test_excluded = excluded.protected_test_excluded,
            created_at = excluded.created_at
        """,
        (
            dataset_id,
            json.dumps(sorted(grouped["train"])),
            json.dumps(sorted(grouped["validation"])),
            json.dumps(sorted(grouped["test"])),
            protected_ok,
            utc_now(),
        ),
    )
    return grouped


def load_policy(connection, dataset_id: str) -> dict:
    row = connection.execute(
        "SELECT * FROM split_policies WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()
    if row is None:
        raise DatasetManagerError(f"{dataset_id} has no split policy")
    if not row["protected_test_excluded"]:
        raise LeakageError(f"{dataset_id} split does not exclude the protected test set")
    policy = {
        "train": json.loads(row["train_files_json"]),
        "validation": json.loads(row["validation_files_json"]),
        "test": json.loads(row["test_files_json"]),
    }
    protected = set(policy["test"])
    if protected.intersection(policy["train"]) or protected.intersection(policy["validation"]):
        raise LeakageError("Split policy overlaps the test files")
    return policy


def target_for_label(label: str) -> str:
    """Map a raw label to the SOC category without reading the test split."""
    cleaned = str(label).strip()
    if cleaned.lower() == "benign":
        return "BENIGN"
    import cic_ids2017

    category = cic_ids2017.category_for_label(cleaned)
    if category:
        return category
    return cleaned or "Unsupported"


def load_split(
    files: list[Path],
    feature_columns: list[str],
    label_column: str,
    per_class_limit: int | None,
    exclude_signatures: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, set[str], int, int]:
    """Load a deduplicated sample. Pass per_class_limit=None for natural distribution."""
    if per_class_limit is not None and per_class_limit <= 0:
        raise DatasetManagerError("per_class_limit must be positive")
    frames: dict[str, list[pd.DataFrame]] = {}
    targets: dict[str, list[pd.Series]] = {}
    counts: dict[str, int] = {}
    signatures = set(exclude_signatures or set())
    duplicate_count = 0
    empty_labels = 0
    label_key = normalise_name(label_column)

    for path in files:
        for chunk in pd.read_csv(path, dtype=str, chunksize=100_000, low_memory=False):
            chunk.columns = [str(column).strip() for column in chunk.columns]
            label_name = next(
                (column for column in chunk.columns if normalise_name(column) == label_key),
                None,
            )
            if label_name is None:
                raise DatasetManagerError(f"{path.name} is missing {label_column}")
            labels = chunk[label_name].fillna("").map(lambda value: str(value).strip())
            features = chunk.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
            features = features.replace([float("inf"), float("-inf")], float("nan"))
            keep_index = []
            keep_targets = []
            for index in chunk.index:
                label = labels.loc[index]
                if not label:
                    empty_labels += 1
                    continue
                signature = record_signature(features.loc[index], label)
                if signature in signatures:
                    duplicate_count += 1
                    continue
                signatures.add(signature)
                target = target_for_label(label)
                if per_class_limit is not None and counts.get(target, 0) >= per_class_limit:
                    continue
                keep_index.append(index)
                keep_targets.append(target)
                counts[target] = counts.get(target, 0) + 1
            if not keep_index:
                continue
            chosen = features.loc[keep_index]
            for target_name in sorted(set(keep_targets)):
                positions = [idx for idx, target in zip(keep_index, keep_targets) if target == target_name]
                frames.setdefault(target_name, []).append(chosen.loc[positions])
                targets.setdefault(target_name, []).append(pd.Series(
                    [target_name] * len(positions),
                    index=positions,
                ))

    if not frames:
        return pd.DataFrame(columns=feature_columns), pd.Series(dtype=object), signatures, duplicate_count, empty_labels
    feature_frame = pd.concat([pd.concat(parts, ignore_index=True) for parts in frames.values()], ignore_index=True)
    target_frame = pd.concat([pd.concat(parts, ignore_index=True) for parts in targets.values()], ignore_index=True)
    return feature_frame, target_frame, signatures, duplicate_count, empty_labels
