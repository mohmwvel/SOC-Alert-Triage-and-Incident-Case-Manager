"""Chunked, read-only external evaluation of the frozen CIC-IDS2017 baseline."""

from __future__ import annotations

import heapq
import json
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dataset_manager.errors import DatasetManagerError
from dataset_manager.integrity import verify_registered_dataset_integrity
from dataset_manager.storage import assert_store_allowed, file_sha256
from soc_health import EXPECTED_BASELINE_SHA256

DATASET_ID = "cic-ddos2019-d5224f73b59f2be7"
SOURCE_ID = "cic-ddos2019"
EXPECTED_FEATURE_SHA256 = (
    "34411a1ebffd81298549bccbc1897110ece3a90c0cbea0a17983f7930f380330"
)
EXPECTED_FEATURE_COUNT = 78
DEFAULT_CHUNK_SIZE = 25_000
EXPECTED_ROWS = 50_063_112
KNOWN_ATTACK_LABELS = (
    "DrDoS_DNS",
    "DrDoS_LDAP",
    "DrDoS_MSSQL",
    "DrDoS_NTP",
    "DrDoS_NetBIOS",
    "DrDoS_SNMP",
    "DrDoS_SSDP",
    "DrDoS_UDP",
    "Syn",
    "TFTP",
    "UDP-lag",
    "WebDDoS",
)

_NORMALIZED_LABELS = {
    "benign": ("BENIGN", 0),
    **{label.casefold(): (label, 1) for label in KNOWN_ATTACK_LABELS},
}
_LABEL_TO_TARGET = {label: item[1] for label, item in _NORMALIZED_LABELS.items()}
_AUC_RECORD_DTYPE = np.dtype([("score", "<f8"), ("positive", "u1")])


def map_ground_truth(value: object) -> tuple[str | None, int | None]:
    """Map known labels to binary ground truth without altering the raw label."""
    if value is None or pd.isna(value):
        return None, None
    mapped = _NORMALIZED_LABELS.get(str(value).strip().casefold())
    return mapped if mapped is not None else (None, None)


def _read_dataset_context(store_dir: Path, dataset_id: str) -> dict:
    store = assert_store_allowed(store_dir)
    catalog_path = store / "catalog.sqlite"
    if not catalog_path.is_file():
        raise DatasetManagerError(f"Dataset catalog is missing: {catalog_path}")

    connection = sqlite3.connect(f"{catalog_path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if dataset is None:
            raise DatasetManagerError(f"Unknown dataset: {dataset_id}")
        if dataset["source_id"] != SOURCE_ID:
            raise DatasetManagerError(
                f"External evaluation requires source {SOURCE_ID}, got {dataset['source_id']}"
            )
        if dataset["status"] != "validated" or dataset["license_decision"] != "pass":
            raise DatasetManagerError(
                "Dataset must pass license and data validation before external evaluation"
            )

        validation = connection.execute(
            """
            SELECT details FROM validations
            WHERE dataset_id = ? AND check_name = 'label_inventory' AND result = 'pass'
            ORDER BY validation_id DESC LIMIT 1
            """,
            (dataset_id,),
        ).fetchone()
        if validation is None:
            raise DatasetManagerError("A passing full label inventory is required")
        inventory = json.loads(validation["details"])

        files = connection.execute(
            """
            SELECT relative_name, absolute_path, byte_size, sha256, row_count, role
            FROM dataset_files WHERE dataset_id = ? ORDER BY relative_name
            """,
            (dataset_id,),
        ).fetchall()
        policy_row = connection.execute(
            """
            SELECT train_files_json, validation_files_json, test_files_json
            FROM split_policies WHERE dataset_id = ?
            """,
            (dataset_id,),
        ).fetchone()
    finally:
        connection.close()

    if not files or policy_row is None:
        raise DatasetManagerError("Dataset files or chronological split policy are missing")
    train_files = json.loads(policy_row["train_files_json"])
    validation_files = json.loads(policy_row["validation_files_json"])
    test_files = json.loads(policy_row["test_files_json"])
    names = {row["relative_name"] for row in files}
    if train_files or validation_files:
        raise DatasetManagerError("Refusing evaluation: dataset has train or validation files")
    if set(test_files) != names or any(row["role"] != "test" for row in files):
        raise DatasetManagerError("Refusing evaluation: every registered file must be test-only")

    extraction_root = (store / "extracted" / dataset_id).resolve()
    verified_files = []
    for row in files:
        path = Path(row["absolute_path"]).resolve()
        try:
            path.relative_to(extraction_root)
        except ValueError as err:
            raise DatasetManagerError(
                f"Dataset file escapes its registered extraction directory: {path}"
            ) from err
        if not path.is_file():
            raise DatasetManagerError(f"Registered dataset file is missing: {path}")
        if row["byte_size"] is not None and path.stat().st_size != row["byte_size"]:
            raise DatasetManagerError(f"Registered dataset file size changed: {path}")
        relative_name = row["relative_name"]
        if int(row["row_count"] or 0) != int(inventory["rows_by_file"].get(relative_name, -1)):
            raise DatasetManagerError(
                f"Validated row count does not match the catalog for {relative_name}"
            )
        verified_files.append({
            "relative_name": relative_name,
            "path": path,
            "byte_size": int(row["byte_size"] or 0),
            "sha256": row["sha256"],
            "row_count": int(row["row_count"] or 0),
            "role": row["role"],
        })

    if int(inventory.get("total_rows", 0)) != EXPECTED_ROWS:
        raise DatasetManagerError(
            f"Validated row inventory changed: expected {EXPECTED_ROWS}, "
            f"got {inventory.get('total_rows')}"
        )
    if int(inventory.get("empty_labels", -1)) != 0:
        raise DatasetManagerError("Validated label inventory contains empty labels")
    if sum(int(count) for count in inventory.get("counts", {}).values()) != EXPECTED_ROWS:
        raise DatasetManagerError("Validated label counts do not equal the expected row count")

    return {
        "store": store,
        "dataset": dict(dataset),
        "files": verified_files,
        "inventory": inventory,
    }


def _binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    actual_positive = y_true.astype(bool)
    predicted_positive = y_pred.astype(bool)
    return _binary_metrics_from_counts(
        int(np.count_nonzero(actual_positive & predicted_positive)),
        int(np.count_nonzero(~actual_positive & predicted_positive)),
        int(np.count_nonzero(actual_positive & ~predicted_positive)),
        int(np.count_nonzero(~actual_positive & ~predicted_positive)),
    )


def _read_feature_manifest(app_directory: Path) -> tuple[list[str], Path, Path]:
    data_dir = app_directory / "testing-data" / "cic-ids2017"
    model_path = data_dir / "best_feature_classifier.joblib"
    feature_path = data_dir / "best_feature_columns.json"
    if not model_path.is_file():
        raise DatasetManagerError(f"Frozen baseline model is missing: {model_path}")
    if not feature_path.is_file():
        raise DatasetManagerError(f"Frozen baseline feature manifest is missing: {feature_path}")
    actual_feature_hash = file_sha256(feature_path)
    if actual_feature_hash.lower() != EXPECTED_FEATURE_SHA256:
        raise DatasetManagerError(
            "Frozen baseline feature manifest SHA-256 does not match its pinned value"
        )
    try:
        features = json.loads(feature_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise DatasetManagerError(f"Cannot read frozen feature manifest: {err}") from err
    if (
        not isinstance(features, list)
        or len(features) != EXPECTED_FEATURE_COUNT
        or any(not isinstance(column, str) for column in features)
        or len(set(features)) != EXPECTED_FEATURE_COUNT
        or "Label" in features
    ):
        raise DatasetManagerError("Frozen baseline feature manifest is invalid")
    return features, model_path, feature_path


def _validate_csv_headers(files: list[dict], feature_columns: list[str]) -> None:
    required = set(feature_columns) | {"Label"}
    for file_info in files:
        header = pd.read_csv(
            file_info["path"],
            dtype=str,
            nrows=0,
            low_memory=False,
        )
        normalized = [str(column).strip() for column in header.columns]
        if len(normalized) != len(set(normalized)):
            raise DatasetManagerError(
                f"Column names collide after whitespace normalization: "
                f"{file_info['relative_name']}"
            )
        missing = sorted(required - set(normalized))
        if missing:
            raise DatasetManagerError(
                f"{file_info['relative_name']} lacks model/label columns: {missing}"
            )


def _verify_model_contract(model) -> tuple[list[str], int]:
    if not isinstance(model, Pipeline):
        raise DatasetManagerError("Pinned baseline is not the expected sklearn Pipeline")
    if [name for name, _ in model.steps] != ["imputer", "classifier"]:
        raise DatasetManagerError("Pinned baseline pipeline steps have changed")
    imputer = model.named_steps["imputer"]
    classifier = model.named_steps["classifier"]
    if not isinstance(imputer, SimpleImputer) or imputer.strategy != "median":
        raise DatasetManagerError("Pinned baseline does not use its expected median imputer")
    if not isinstance(classifier, ExtraTreesClassifier):
        raise DatasetManagerError("Pinned baseline classifier is not ExtraTreesClassifier")
    expected_params = {
        "n_estimators": 80,
        "max_depth": 28,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 42,
    }
    changed = {
        name: getattr(classifier, name)
        for name, expected in expected_params.items()
        if getattr(classifier, name) != expected
    }
    if changed:
        raise DatasetManagerError(f"Pinned ExtraTrees parameters differ: {changed}")
    classes = [str(value) for value in model.classes_]
    if len(classes) != 2 or set(classes) != {"BENIGN", "Brute Force"}:
        raise DatasetManagerError(f"Unexpected frozen baseline target classes: {classes}")
    if not hasattr(imputer, "statistics_") or len(imputer.statistics_) != EXPECTED_FEATURE_COUNT:
        raise DatasetManagerError("Frozen median-imputer statistics are missing or mis-sized")
    positive_indices = [index for index, value in enumerate(classes) if value != "BENIGN"]
    if len(positive_indices) != 1:
        raise DatasetManagerError(f"Cannot identify a unique malicious model class: {classes}")
    return classes, positive_indices[0]


class ExternalAucAccumulator:
    """Exact tie-aware ROC-AUC and average precision using bounded disk-backed runs."""

    def __init__(
        self,
        scratch_dir: Path,
        *,
        run_records: int = 250_000,
        merge_fan_in: int = 32,
        io_block_records: int = 65_536,
    ) -> None:
        if run_records < 1 or merge_fan_in < 2 or io_block_records < 1:
            raise ValueError("AUC run, merge, and block sizes must be positive")
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.run_records = run_records
        self.merge_fan_in = merge_fan_in
        self.io_block_records = io_block_records
        self.buffer = np.empty(run_records, dtype=_AUC_RECORD_DTYPE)
        self.buffer_count = 0
        self.run_paths: list[Path] = []
        self.positive_count = 0
        self.negative_count = 0

    def add(self, scores: np.ndarray, positive: np.ndarray) -> None:
        scores = np.asarray(scores, dtype=np.float64)
        positive = np.asarray(positive, dtype=np.uint8)
        if scores.ndim != 1 or positive.ndim != 1 or len(scores) != len(positive):
            raise ValueError("AUC scores and labels must be equal-length vectors")
        if not np.isfinite(scores).all():
            raise DatasetManagerError("Non-finite model probability encountered")
        if (positive > 1).any():
            raise ValueError("Binary AUC labels must contain only 0 and 1")
        self.positive_count += int(positive.sum())
        self.negative_count += int(len(positive) - positive.sum())

        offset = 0
        while offset < len(scores):
            take = min(self.run_records - self.buffer_count, len(scores) - offset)
            end = self.buffer_count + take
            self.buffer["score"][self.buffer_count:end] = scores[offset:offset + take]
            self.buffer["positive"][self.buffer_count:end] = positive[offset:offset + take]
            self.buffer_count = end
            offset += take
            if self.buffer_count == self.run_records:
                self._flush_run()

    def _flush_run(self) -> None:
        if self.buffer_count == 0:
            return
        records = self.buffer[:self.buffer_count].copy()
        records.sort(order="score", kind="quicksort")
        path = self.scratch_dir / f"auc-run-{len(self.run_paths):06d}.bin"
        records.tofile(path)
        self.run_paths.append(path)
        self.buffer_count = 0

    def _merge_group(self, paths: list[Path], destination: Path) -> None:
        readers = [_SortedRunReader(path, self.io_block_records) for path in paths]
        heap: list[tuple[float, int]] = []
        for index, reader in enumerate(readers):
            score = reader.peek_score()
            if score is not None:
                heapq.heappush(heap, (score, index))
        try:
            with destination.open("wb") as output:
                while heap:
                    _, reader_index = heapq.heappop(heap)
                    reader = readers[reader_index]
                    boundary = heap[0][0] if heap else None
                    if boundary is None:
                        reader.write_remaining(output)
                    else:
                        reader.write_through(output, boundary)
                    next_score = reader.peek_score()
                    if next_score is not None:
                        heapq.heappush(heap, (next_score, reader_index))
        finally:
            for reader in readers:
                reader.close()

    def _merged_run(self) -> Path:
        self._flush_run()
        if not self.run_paths:
            raise DatasetManagerError("No valid rows were available for AUC")
        paths = list(self.run_paths)
        pass_number = 0
        while len(paths) > 1:
            next_paths: list[Path] = []
            for group_number, start in enumerate(range(0, len(paths), self.merge_fan_in)):
                group = paths[start:start + self.merge_fan_in]
                if len(group) == 1:
                    next_paths.append(group[0])
                    continue
                destination = self.scratch_dir / (
                    f"auc-merge-{pass_number:03d}-{group_number:06d}.bin"
                )
                self._merge_group(group, destination)
                next_paths.append(destination)
            retained = set(next_paths)
            for path in paths:
                if path not in retained:
                    path.unlink()
            paths = next_paths
            pass_number += 1
        return paths[0]

    def _consume_sorted(self, path: Path) -> tuple[float | None, float | None]:
        positives = self.positive_count
        negatives = self.negative_count
        if positives == 0 or negatives == 0:
            return None, None

        seen_positive = 0
        seen_negative = 0
        roc_numerator = 0.0
        average_precision = 0.0
        pending_score: float | None = None
        pending_positive = 0
        pending_negative = 0

        def consume_groups(pos_counts: np.ndarray, neg_counts: np.ndarray) -> None:
            nonlocal seen_positive, seen_negative, roc_numerator, average_precision
            if len(pos_counts) == 0:
                return
            pos_before = seen_positive + np.cumsum(pos_counts, dtype=np.int64) - pos_counts
            neg_before = seen_negative + np.cumsum(neg_counts, dtype=np.int64) - neg_counts
            roc_numerator += float(
                np.sum(pos_counts * (neg_before + 0.5 * neg_counts), dtype=np.float64)
            )
            predicted_positive = positives - pos_before
            predicted_negative = negatives - neg_before
            precision_at_threshold = predicted_positive / (
                predicted_positive + predicted_negative
            )
            average_precision += float(
                np.sum((pos_counts / positives) * precision_at_threshold)
            )
            seen_positive += int(pos_counts.sum())
            seen_negative += int(neg_counts.sum())

        with path.open("rb") as stream:
            while True:
                records = np.fromfile(
                    stream,
                    dtype=_AUC_RECORD_DTYPE,
                    count=self.io_block_records,
                )
                if len(records) == 0:
                    break
                scores = records["score"]
                boundaries = np.flatnonzero(scores[1:] != scores[:-1]) + 1
                starts = np.concatenate((np.array([0]), boundaries))
                ends = np.concatenate((boundaries, np.array([len(records)])))
                group_sizes = ends - starts
                group_positive = np.add.reduceat(
                    records["positive"].astype(np.int64),
                    starts,
                )
                group_negative = group_sizes.astype(np.int64) - group_positive
                group_scores = scores[starts]

                if pending_score is not None:
                    if group_scores[0] == pending_score:
                        group_positive[0] += pending_positive
                        group_negative[0] += pending_negative
                    else:
                        consume_groups(
                            np.array([pending_positive], dtype=np.int64),
                            np.array([pending_negative], dtype=np.int64),
                        )
                    pending_score = None

                if len(group_scores) > 1:
                    consume_groups(group_positive[:-1], group_negative[:-1])
                pending_score = float(group_scores[-1])
                pending_positive = int(group_positive[-1])
                pending_negative = int(group_negative[-1])

        if pending_score is not None:
            consume_groups(
                np.array([pending_positive], dtype=np.int64),
                np.array([pending_negative], dtype=np.int64),
            )
        if seen_positive != positives or seen_negative != negatives:
            raise DatasetManagerError("External AUC sort lost or duplicated score records")
        return roc_numerator / (positives * negatives), average_precision

    def finish(self) -> dict:
        sorted_path = self._merged_run()
        roc_auc, pr_auc = self._consume_sorted(sorted_path)
        return {
            "roc_auc": roc_auc,
            "pr_auc_average_precision": pr_auc,
            "roc_auc_status": "defined" if roc_auc is not None else "undefined_single_class",
            "pr_auc_status": "defined" if pr_auc is not None else "undefined_single_class",
            "valid_positive_scores": self.positive_count,
            "valid_negative_scores": self.negative_count,
        }


class _SortedRunReader:
    def __init__(self, path: Path, block_records: int) -> None:
        self.stream = path.open("rb")
        self.block_records = block_records
        self.records = np.empty(0, dtype=_AUC_RECORD_DTYPE)
        self.position = 0

    def _read_block(self) -> bool:
        self.records = np.fromfile(
            self.stream,
            dtype=_AUC_RECORD_DTYPE,
            count=self.block_records,
        )
        self.position = 0
        return len(self.records) > 0

    def peek_score(self) -> float | None:
        while self.position >= len(self.records):
            if not self._read_block():
                return None
        return float(self.records["score"][self.position])

    def _write_slice(self, output, end: int) -> None:
        self.records[self.position:end].tofile(output)
        self.position = end

    def write_through(self, output, boundary: float) -> None:
        while True:
            score = self.peek_score()
            if score is None or score > boundary:
                return
            remaining_scores = self.records["score"][self.position:]
            count = int(np.searchsorted(remaining_scores, boundary, side="right"))
            if count == 0:
                raise DatasetManagerError("External AUC merge could not advance its run")
            self._write_slice(output, self.position + count)

    def write_remaining(self, output) -> None:
        while self.peek_score() is not None:
            self._write_slice(output, len(self.records))

    def close(self) -> None:
        self.stream.close()


def _binary_metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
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
        "confusion_matrix": {
            "labels": ["BENIGN", "MALICIOUS"],
            "rows_actual_columns_predicted": [[tn, fp], [fn, tp]],
        },
    }


def _score_csv_files(
    files: list[dict],
    feature_columns: list[str],
    model,
    model_classes: list[str],
    positive_model_index: int,
    scratch_dir: Path,
    *,
    chunk_size: int,
    expected_rows: int,
    expected_labels: dict[str, int],
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    auc = ExternalAucAccumulator(scratch_dir)
    raw_label_counts: Counter[str] = Counter()
    normalized_label_counts: Counter[str] = Counter()
    family_support: Counter[str] = Counter()
    family_detected: Counter[str] = Counter()
    invalid_label_counts: Counter[str] = Counter()
    totals = {
        "rows_read": 0,
        "rows_scored": 0,
        "metric_rows": 0,
        "invalid_label_rows": 0,
        "rows_with_missing_features": 0,
        "missing_feature_cells": 0,
        "infinite_feature_cells": 0,
        "all_features_invalid_rows": 0,
    }
    tp = fp = fn = tn = 0
    expected_labels_normalized = Counter({
        str(label).strip().casefold(): int(count)
        for label, count in expected_labels.items()
    })
    known_names = set(_NORMALIZED_LABELS)
    class_is_malicious = np.array(
        [model_class != "BENIGN" for model_class in model_classes],
        dtype=bool,
    )
    records_seen_by_file: dict[str, int] = {}
    wanted_columns = set(feature_columns) | {"Label"}

    for file_info in files:
        file_rows = 0
        reader = pd.read_csv(
            file_info["path"],
            dtype=str,
            low_memory=False,
            chunksize=chunk_size,
            usecols=lambda column: str(column).strip() in wanted_columns,
        )
        for chunk in reader:
            chunk.columns = [str(column).strip() for column in chunk.columns]
            if "Label" not in chunk.columns:
                raise DatasetManagerError(
                    f"{file_info['relative_name']} lost its Label column while reading"
                )
            if len(chunk.columns) != len(set(chunk.columns)):
                raise DatasetManagerError(
                    f"Column names collide after normalization in {file_info['relative_name']}"
                )

            labels_raw = chunk["Label"].fillna("").astype(str)
            labels_normalized = labels_raw.str.strip().str.casefold()
            mapped = labels_normalized.map(_LABEL_TO_TARGET)
            label_valid = mapped.notna().to_numpy()
            truth_all = mapped.fillna(0).to_numpy(dtype=np.uint8)

            raw_counts = labels_raw.value_counts(dropna=False)
            for label, count in raw_counts.items():
                raw_label_counts[str(label)] += int(count)
            normalized_counts = labels_normalized.value_counts(dropna=False)
            for label, count in normalized_counts.items():
                normalized_label_counts[str(label)] += int(count)
            invalid_counts = labels_raw.loc[~label_valid].value_counts(dropna=False)
            for label, count in invalid_counts.items():
                invalid_label_counts[str(label)] += int(count)

            features = chunk.reindex(columns=feature_columns).apply(
                pd.to_numeric,
                errors="coerce",
            )
            numeric_values = features.to_numpy(dtype=np.float64, copy=False)
            infinite_mask = np.isinf(numeric_values)
            totals["infinite_feature_cells"] += int(infinite_mask.sum())
            if infinite_mask.any():
                features = features.replace([float("inf"), float("-inf")], float("nan"))
            missing_mask = features.isna()
            totals["missing_feature_cells"] += int(missing_mask.to_numpy().sum())
            row_missing = missing_mask.any(axis=1).to_numpy()
            all_invalid = missing_mask.all(axis=1).to_numpy()
            totals["rows_with_missing_features"] += int(row_missing.sum())
            totals["all_features_invalid_rows"] += int(all_invalid.sum())
            totals["invalid_label_rows"] += int((~label_valid).sum())
            totals["rows_read"] += len(chunk)
            file_rows += len(chunk)

            feature_positions = np.flatnonzero(~all_invalid)
            if len(feature_positions):
                infer_features = features.iloc[feature_positions].reindex(
                    columns=feature_columns
                )
                probabilities = np.asarray(model.predict_proba(infer_features), dtype=np.float64)
                if probabilities.shape != (len(feature_positions), len(model_classes)):
                    raise DatasetManagerError(
                        f"Unexpected probability matrix shape: {probabilities.shape}"
                    )
                if not np.isfinite(probabilities).all():
                    raise DatasetManagerError("Frozen model returned non-finite probabilities")
                if ((probabilities < -1e-12) | (probabilities > 1 + 1e-12)).any():
                    raise DatasetManagerError("Frozen model returned probabilities outside [0, 1]")
                predicted_indices = np.argmax(probabilities, axis=1)
                predicted_malicious = class_is_malicious[predicted_indices]
                scores = probabilities[:, positive_model_index]
                totals["rows_scored"] += len(feature_positions)

                feature_labels_valid = label_valid[feature_positions]
                metric_positions = np.flatnonzero(feature_labels_valid)
                if len(metric_positions):
                    actual = truth_all[feature_positions[metric_positions]]
                    predicted = predicted_malicious[metric_positions]
                    actual_positive = actual.astype(bool)
                    tp += int(np.count_nonzero(actual_positive & predicted))
                    fp += int(np.count_nonzero(~actual_positive & predicted))
                    fn += int(np.count_nonzero(actual_positive & ~predicted))
                    tn += int(np.count_nonzero(~actual_positive & ~predicted))
                    totals["metric_rows"] += len(metric_positions)

                    mapped_labels = labels_normalized.iloc[
                        feature_positions[metric_positions]
                    ]
                    attack_mask = actual_positive
                    if attack_mask.any():
                        attack_names = mapped_labels.iloc[
                            np.flatnonzero(attack_mask)
                        ].value_counts()
                        detected_names = mapped_labels.iloc[
                            np.flatnonzero(attack_mask & predicted)
                        ].value_counts()
                        for normalized_name, count in attack_names.items():
                            canonical_name = _NORMALIZED_LABELS[str(normalized_name)][0]
                            family_support[canonical_name] += int(count)
                        for normalized_name, count in detected_names.items():
                            canonical_name = _NORMALIZED_LABELS[str(normalized_name)][0]
                            family_detected[canonical_name] += int(count)

                    auc.add(scores[metric_positions], actual)

            records_seen_by_file[file_info["relative_name"]] = file_rows
            if progress:
                progress(file_info["relative_name"], totals["rows_read"], expected_rows)

        records_seen_by_file[file_info["relative_name"]] = file_rows
        if file_rows != file_info["row_count"]:
            raise DatasetManagerError(
                f"Read {file_rows} rows from {file_info['relative_name']}; "
                f"catalog expected {file_info['row_count']}"
            )

    if totals["rows_read"] != expected_rows:
        raise DatasetManagerError(
            f"Read {totals['rows_read']} rows; validated inventory expected {expected_rows}"
        )
    if Counter(normalized_label_counts) != expected_labels_normalized:
        raise DatasetManagerError(
            "Streamed label distribution does not match the validated label inventory"
        )

    auc_metrics = auc.finish()
    auc_metrics["pr_auc"] = auc_metrics["pr_auc_average_precision"]
    confusion = _binary_metrics_from_counts(tp, fp, fn, tn)
    metric_rows = tp + fp + fn + tn
    auc_denominator = auc_metrics["valid_positive_scores"] + auc_metrics[
        "valid_negative_scores"
    ]
    metrics = {
        **confusion,
        **auc_metrics,
        "predicted_malicious_count": tp + fp,
        "positive_prevalence": (tp + fn) / metric_rows if metric_rows else None,
        "pr_auc_no_skill_baseline": (
            auc_metrics["valid_positive_scores"] / auc_denominator
            if auc_denominator
            else None
        ),
    }
    class_distribution = {
        "benign": int(normalized_label_counts.get("benign", 0)),
        "malicious": int(sum(
            count for label, count in normalized_label_counts.items()
            if label in known_names and label != "benign"
        )),
        "invalid_label": int(totals["invalid_label_rows"]),
        "original_labels": dict(sorted(raw_label_counts.items())),
    }
    per_attack = {}
    for label in KNOWN_ATTACK_LABELS:
        support = family_support[label]
        detected = family_detected[label]
        per_attack[label] = {
            "support": support,
            "detected": detected,
            "missed": support - detected,
            "recall": detected / support if support else None,
        }
    return {
            "metrics": metrics,
        "class_distribution": class_distribution,
        "per_attack_recall": per_attack,
        "row_accounting": {
            **totals,
            "parser_rows_skipped": 0,
            "parser_policy": "strict; malformed CSV input aborts the run",
            "skipped_from_metrics_invalid_label": int(
                sum(invalid_label_counts.values())
            ),
            "skipped_from_metrics_all_features_invalid": totals[
                "all_features_invalid_rows"
            ],
            "rows_by_file": records_seen_by_file,
            "invalid_label_values": dict(sorted(invalid_label_counts.items())),
            "exclusion_reason_counts_may_overlap": True,
        },
    }


def evaluate_frozen_baseline(
    store_dir: Path,
    dataset_id: str = DATASET_ID,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Evaluate the pinned live baseline on an external test-only dataset."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    from dataset_manager.storage import app_dir

    integrity = verify_registered_dataset_integrity(store_dir, dataset_id)
    context = _read_dataset_context(store_dir, dataset_id)
    features, model_path, feature_path = _read_feature_manifest(app_dir())
    _validate_csv_headers(context["files"], features)
    store = context["store"]
    evaluation_root = store / "evaluations"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(store).free
    required_scratch = 2 * 1024**3
    if free_bytes < required_scratch:
        raise DatasetManagerError(
            f"External exact-AUC evaluation needs at least 2 GiB free scratch space; "
            f"available: {free_bytes:,} bytes"
        )

    model_hash_before = file_sha256(model_path)
    if model_hash_before.lower() != EXPECTED_BASELINE_SHA256.lower():
        raise DatasetManagerError(
            "Frozen baseline SHA-256 does not match its pinned value; refusing to load"
        )

    from joblib import load

    model = load(model_path)
    model_classes, positive_model_index = _verify_model_contract(model)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    report_path = evaluation_root / f"{dataset_id}-{run_id}.json"
    with tempfile.TemporaryDirectory(
        prefix=f".{dataset_id}-{run_id}-",
        dir=evaluation_root,
    ) as scratch_name:
        scores = _score_csv_files(
            context["files"],
            features,
            model,
            model_classes,
            positive_model_index,
            Path(scratch_name),
            chunk_size=chunk_size,
            expected_rows=int(context["inventory"]["total_rows"]),
            expected_labels=context["inventory"]["counts"],
            progress=progress,
        )

    model_hash_after = file_sha256(model_path)
    if model_hash_after.lower() != model_hash_before.lower():
        raise DatasetManagerError(
            "Frozen baseline SHA-256 changed during evaluation; report not written"
        )

    report = {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": time.monotonic() - started,
        "dataset_id": dataset_id,
        "report_path": str(report_path.resolve()),
        "dataset_source_id": SOURCE_ID,
        "dataset_status_before": context["dataset"]["status"],
        "split_policy": {
            "train_files": [],
            "validation_files": [],
            "test_files": [row["relative_name"] for row in context["files"]],
            "test_only_enforced": True,
        },
        "input_files": [
            {
                "relative_name": row["relative_name"],
                "byte_size": row["byte_size"],
                "sha256_registered_at_import": row["sha256"],
                "sha256_verified_before_evaluation": integrity["files"][
                    row["relative_name"]
                ],
                "row_count_validated": row["row_count"],
            }
            for row in context["files"]
        ],
        "dataset_integrity": {
            "archive_sha256_verified_before_evaluation": integrity["archive_sha256"],
            "all_registered_csv_sha256_verified_before_evaluation": True,
            "archive_manifest_consistent": True,
        },
        "model": {
            "detector_id": "live_extratrees80_baseline",
            "path": str(model_path),
            "sha256_before": model_hash_before,
            "sha256_after": model_hash_after,
            "hash_verified_unchanged": True,
            "estimator": "sklearn.pipeline.Pipeline(SimpleImputer(median), ExtraTreesClassifier)",
            "classes": model_classes,
            "feature_manifest": str(feature_path),
            "feature_manifest_sha256": file_sha256(feature_path),
            "feature_count": len(features),
            "feature_order": features,
            "preprocessing_refit": False,
            "thresholds_tuned": False,
            "hard_decision": "argmax of frozen model probabilities; BENIGN is negative",
            "malicious_score": "sum of predict_proba values for non-BENIGN classes",
        },
        "method": {
            "chunk_size": chunk_size,
            "ground_truth": "BENIGN vs MALICIOUS; original attack labels retained",
            "attack_family_classification": False,
            "roc_auc_method": "exact tie-aware rank AUC using external sorted runs",
            "pr_auc_method": "exact non-interpolated Average Precision",
            "all_feature_invalid_rows_excluded_from_metrics": True,
            "invalid_labels_excluded_from_metrics": True,
        },
        **scores,
        "limitations": [
            "The frozen CIC-IDS2017 model was trained for BENIGN and Brute Force, not CIC-DDoS2019 attack families.",
            "A malicious alert is binary detection and is not an attack-family prediction.",
            "Interpret PR-AUC against the positive-prevalence no-skill baseline because this test set is highly imbalanced.",
            "This test-only external evaluation does not establish production readiness or cross-dataset feature-semantic equivalence.",
        ],
    }
    report_path = report_path.resolve()
    try:
        report_path.relative_to(store.resolve())
    except ValueError as err:
        raise DatasetManagerError(f"Evaluation report path escaped the store: {report_path}") from err
    if report_path.exists():
        raise DatasetManagerError(f"Refusing to overwrite an existing report: {report_path}")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
