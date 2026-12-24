"""Isolated binary CIC-DDoS2019 development experiment; never updates the registry."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from dataset_manager.errors import DatasetManagerError
from dataset_manager.external_evaluation import (
    DATASET_ID,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_FEATURE_SHA256,
    KNOWN_ATTACK_LABELS,
    _read_dataset_context,
)
from dataset_manager.integrity import verify_registered_dataset_integrity
from dataset_manager.storage import file_sha256

APP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_STORE = APP_DIR / "dataset_manager_store"
DEFAULT_OUTPUT_ROOT = DEFAULT_STORE / "experimental_binary_runs"
BENIGN_LIMIT = 50_000
ATTACK_FAMILY_LIMIT = 5_000
DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_RANDOM_STATE = 42
PROGRESS_INTERVAL = 1_000_000
LABEL_LOOKUP = {
    "benign": "BENIGN",
    **{label.casefold(): label for label in KNOWN_ATTACK_LABELS},
}
CLASS_ORDER = ("BENIGN", *KNOWN_ATTACK_LABELS)


def _read_feature_contract(app_dir: Path) -> tuple[list[str], str]:
    path = app_dir / "testing-data" / "cic-ids2017" / "best_feature_columns.json"
    if not path.is_file():
        raise DatasetManagerError(f"Existing 78-feature manifest is missing: {path}")
    try:
        feature_columns = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise DatasetManagerError(f"Cannot read feature manifest {path}: {err}") from err
    digest = file_sha256(path)
    if digest.lower() != EXPECTED_FEATURE_SHA256:
        raise DatasetManagerError("The existing 78-feature manifest hash does not match its pin")
    if (
        not isinstance(feature_columns, list)
        or len(feature_columns) != EXPECTED_FEATURE_COUNT
        or any(not isinstance(column, str) or not column for column in feature_columns)
        or len(set(feature_columns)) != EXPECTED_FEATURE_COUNT
    ):
        raise DatasetManagerError("The existing 78-feature manifest is invalid")
    forbidden = {
        "label",
        "timestamp",
        "source ip",
        "destination ip",
        "flow id",
        "unnamed: 0",
    }
    if any(column.strip().casefold() in forbidden for column in feature_columns):
        raise DatasetManagerError("The existing feature manifest includes a forbidden identity/label field")
    return feature_columns, digest


def _preflight_headers(files: list[dict], feature_columns: list[str]) -> None:
    required = set(feature_columns) | {"Label"}
    for file_info in files:
        try:
            header = pd.read_csv(
                file_info["path"],
                dtype=str,
                nrows=0,
                low_memory=False,
            )
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as err:
            raise DatasetManagerError(
                f"Cannot read CSV header for {file_info['relative_name']}: {err}"
            ) from err
        columns = [str(column).strip() for column in header.columns]
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        if duplicates:
            raise DatasetManagerError(
                f"{file_info['relative_name']} has duplicate normalized columns: {duplicates}"
            )
        missing = sorted(required - set(columns))
        if missing:
            raise DatasetManagerError(
                f"{file_info['relative_name']} is incompatible with the 78-feature contract; "
                f"missing {missing}"
            )


def _sample_caps() -> dict[str, int]:
    return {
        "BENIGN": BENIGN_LIMIT,
        **{label: ATTACK_FAMILY_LIMIT for label in KNOWN_ATTACK_LABELS},
    }


def _stream_sample_csvs(
    files: list[dict],
    feature_columns: list[str],
    *,
    caps: dict[str, int] | None = None,
    required_labels: tuple[str, ...] = CLASS_ORDER,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict:
    if chunk_size < 1:
        raise DatasetManagerError("CSV chunk size must be positive")
    limits = dict(caps or _sample_caps())
    if set(limits) != set(CLASS_ORDER) or any(limit < 1 for limit in limits.values()):
        raise DatasetManagerError("Sampling caps must cover BENIGN and every known DDoS family")

    required_columns = set(feature_columns) | {"Label"}
    rng = np.random.default_rng(random_state)
    reservoirs: dict[str, np.ndarray] = {}
    priorities: dict[str, np.ndarray] = {}
    raw_counts: Counter[str] = Counter()
    file_row_counts: Counter[str] = Counter()
    total_rows = 0
    all_invalid_feature_rows = 0
    invalid_feature_cells = 0
    next_progress = PROGRESS_INTERVAL

    for file_info in files:
        logging.info("Streaming %s", file_info["relative_name"])
        try:
            reader = pd.read_csv(
                file_info["path"],
                dtype=str,
                chunksize=chunk_size,
                low_memory=False,
                usecols=lambda name: str(name).strip() in required_columns,
            )
            for chunk in reader:
                chunk.columns = [str(column).strip() for column in chunk.columns]
                if "Label" not in chunk.columns:
                    raise DatasetManagerError(
                        f"{file_info['relative_name']} is missing Label while streaming"
                    )

                labels = chunk["Label"].fillna("").astype(str).str.strip()
                empty_count = int(labels.eq("").sum())
                if empty_count:
                    raise DatasetManagerError(
                        f"{file_info['relative_name']} contains {empty_count} empty labels"
                    )
                raw_counts.update({
                    str(label): int(count)
                    for label, count in labels.value_counts().items()
                })
                mapped = labels.str.casefold().map(LABEL_LOOKUP)
                unknown_labels = sorted(labels[mapped.isna()].unique().tolist())
                if unknown_labels:
                    raise DatasetManagerError(
                        "Unsupported CIC-DDoS2019 labels encountered: "
                        + ", ".join(unknown_labels)
                    )

                numeric = chunk.reindex(columns=feature_columns).apply(
                    pd.to_numeric,
                    errors="coerce",
                )
                values = numeric.to_numpy(dtype=np.float64, copy=True)
                nonfinite = ~np.isfinite(values)
                invalid_feature_cells += int(nonfinite.sum())
                values[nonfinite] = np.nan
                valid_rows = ~np.isnan(values).all(axis=1)
                all_invalid_feature_rows += int((~valid_rows).sum())
                mapped_values = mapped.to_numpy(dtype=object)

                for label in np.unique(mapped_values[valid_rows]):
                    indices = np.flatnonzero(valid_rows & (mapped_values == label))
                    new_values = values[indices]
                    new_priorities = rng.random(len(indices))
                    old_values = reservoirs.get(label)
                    if old_values is not None:
                        new_values = np.concatenate((old_values, new_values), axis=0)
                        new_priorities = np.concatenate((priorities[label], new_priorities))

                    cap = limits[label]
                    if len(new_values) > cap:
                        keep = np.argpartition(new_priorities, cap - 1)[:cap]
                        new_values = new_values[keep]
                        new_priorities = new_priorities[keep]
                    reservoirs[label] = new_values
                    priorities[label] = new_priorities

                chunk_rows = len(chunk)
                total_rows += chunk_rows
                file_row_counts[file_info["relative_name"]] += chunk_rows
                if total_rows >= next_progress:
                    logging.info("Scanned %s rows", f"{total_rows:,}")
                    while next_progress <= total_rows:
                        next_progress += PROGRESS_INTERVAL
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as err:
            raise DatasetManagerError(
                f"Cannot stream {file_info['relative_name']}: {err}"
            ) from err

    expected_labels = set(required_labels)
    if not expected_labels or not expected_labels.issubset(CLASS_ORDER):
        raise DatasetManagerError("Required labels must be known CIC-DDoS2019 classes")
    observed_labels = {
        LABEL_LOOKUP[label.casefold()]
        for label in raw_counts
    }
    if observed_labels != expected_labels:
        raise DatasetManagerError(
            "Observed label families differ from the supported CIC-DDoS2019 inventory: "
            f"missing={sorted(expected_labels - observed_labels)}, "
            f"extra={sorted(observed_labels - expected_labels)}"
        )
    missing_samples = {
        label: len(reservoirs.get(label, ()))
        for label in required_labels
        if len(reservoirs.get(label, ())) < 5
    }
    if missing_samples:
        raise DatasetManagerError(
            "Insufficient valid samples for a stratified 80/20 split: "
            + ", ".join(f"{label}={count}" for label, count in missing_samples.items())
        )

    sampled_values = np.concatenate(
        [reservoirs[label] for label in required_labels],
        axis=0,
    )
    sampled_labels = np.concatenate([
        np.full(len(reservoirs[label]), label, dtype=object)
        for label in required_labels
    ])
    return {
        "features": sampled_values,
        "raw_labels": sampled_labels,
        "raw_label_counts": dict(sorted(raw_counts.items())),
        "rows_by_file": dict(sorted(file_row_counts.items())),
        "rows_scanned": total_rows,
        "all_invalid_feature_rows_skipped": all_invalid_feature_rows,
        "nonfinite_feature_cells_coerced_to_nan": invalid_feature_cells,
        "sample_counts": {
            label: len(reservoirs.get(label, ()))
            for label in CLASS_ORDER
        },
    }


def _stratified_indices(raw_labels: np.ndarray, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    if len(raw_labels) < 2:
        raise DatasetManagerError("Not enough sampled rows for train/validation splitting")
    try:
        train_indices, validation_indices = train_test_split(
            np.arange(len(raw_labels)),
            test_size=0.2,
            random_state=random_state,
            stratify=raw_labels,
        )
    except ValueError as err:
        raise DatasetManagerError(f"Cannot stratify the 80/20 split: {err}") from err
    return train_indices, validation_indices


def _candidate_classifiers(random_state: int, n_jobs: int) -> list[tuple[str, object, dict]]:
    return [
        (
            "ExtraTrees",
            ExtraTreesClassifier(
                n_estimators=100,
                max_depth=24,
                min_samples_leaf=2,
                n_jobs=n_jobs,
                random_state=random_state,
            ),
            {
                "n_estimators": 100,
                "max_depth": 24,
                "min_samples_leaf": 2,
                "n_jobs": n_jobs,
                "random_state": random_state,
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=24,
                min_samples_leaf=2,
                n_jobs=n_jobs,
                random_state=random_state,
            ),
            {
                "n_estimators": 100,
                "max_depth": 24,
                "min_samples_leaf": 2,
                "n_jobs": n_jobs,
                "random_state": random_state,
            },
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.1,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                early_stopping=True,
                random_state=random_state,
            ),
            {
                "max_iter": 100,
                "learning_rate": 0.1,
                "max_leaf_nodes": 31,
                "l2_regularization": 1.0,
                "early_stopping": True,
                "random_state": random_state,
            },
        ),
    ]


def _evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
    raw_validation_labels: np.ndarray,
) -> dict:
    if len(classes) != 2 or set(classes) != {"BENIGN", "MALICIOUS"}:
        raise DatasetManagerError(f"Unexpected binary classifier classes: {classes}")
    positive_index = classes.index("MALICIOUS")
    malicious_probability = probabilities[:, positive_index]
    predictions = np.where(malicious_probability >= 0.5, "MALICIOUS", "BENIGN")
    matrix = confusion_matrix(y_true, predictions, labels=["BENIGN", "MALICIOUS"])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    negatives = tn + fp
    per_family = {}
    for family in KNOWN_ATTACK_LABELS:
        mask = raw_validation_labels == family
        support = int(mask.sum())
        detected = int((predictions[mask] == "MALICIOUS").sum()) if support else 0
        per_family[family] = {
            "support": support,
            "detected": detected,
            "recall": detected / support if support else None,
        }
    return {
        "threshold": 0.5,
        "probability_classes": classes,
        "malicious_probability_index": positive_index,
        "confusion_matrix_labels": ["BENIGN", "MALICIOUS"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": float(precision_score(
            y_true, predictions, pos_label="MALICIOUS", zero_division=0
        )),
        "recall": float(recall_score(
            y_true, predictions, pos_label="MALICIOUS", zero_division=0
        )),
        "f1": float(f1_score(
            y_true, predictions, pos_label="MALICIOUS", zero_division=0
        )),
        "false_positive_rate": fp / negatives if negatives else None,
        "roc_auc": float(roc_auc_score(
            y_true == "MALICIOUS",
            malicious_probability,
        )),
        "average_precision": float(average_precision_score(
            y_true == "MALICIOUS",
            malicious_probability,
        )),
        "per_attack_family": per_family,
    }


def _counts(values: np.ndarray) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def run_experiment(
    *,
    store_dir: Path = DEFAULT_STORE,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    app_dir: Path = APP_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = 2,
) -> dict:
    if n_jobs < 1:
        raise DatasetManagerError("n_jobs must be positive")

    started = time.perf_counter()
    logging.info("Verifying registered archive, manifest, and extracted CSV hashes")
    integrity = verify_registered_dataset_integrity(store_dir, DATASET_ID)
    context = _read_dataset_context(store_dir, DATASET_ID)
    feature_columns, feature_hash = _read_feature_contract(app_dir)
    _preflight_headers(context["files"], feature_columns)
    logging.info("Integrity and all 78-feature CSV headers passed preflight")

    sampled = _stream_sample_csvs(
        context["files"],
        feature_columns,
        chunk_size=chunk_size,
        random_state=random_state,
    )
    inventory = context["inventory"]
    expected_label_counts = {
        str(label): int(count)
        for label, count in inventory["counts"].items()
    }
    expected_rows_by_file = {
        str(name): int(count)
        for name, count in inventory["rows_by_file"].items()
    }
    if sampled["raw_label_counts"] != expected_label_counts:
        raise DatasetManagerError("Streamed label counts do not match the validated inventory")
    if sampled["rows_by_file"] != expected_rows_by_file:
        raise DatasetManagerError("Streamed per-file row counts do not match the validated inventory")
    if sampled["rows_scanned"] != int(inventory["total_rows"]):
        raise DatasetManagerError("Streamed row count does not match the validated inventory")

    features = sampled["features"]
    raw_labels = sampled["raw_labels"]
    train_indices, validation_indices = _stratified_indices(raw_labels, random_state)
    x_train = features[train_indices]
    x_validation = features[validation_indices]
    y_train = np.where(raw_labels[train_indices] == "BENIGN", "BENIGN", "MALICIOUS")
    y_validation = np.where(
        raw_labels[validation_indices] == "BENIGN",
        "BENIGN",
        "MALICIOUS",
    )
    raw_validation_labels = raw_labels[validation_indices]
    empty_training_features = [
        feature_columns[index]
        for index in np.flatnonzero(np.isnan(x_train).all(axis=0))
    ]
    if empty_training_features:
        raise DatasetManagerError(
            "Cannot preserve all 78 features; these are entirely invalid in the training sample: "
            + ", ".join(empty_training_features)
        )

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = (
        "cic-ddos2019-binary-dev-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid4().hex[:8]
    )
    final_dir = output_root / run_id
    if final_dir.exists():
        raise DatasetManagerError(f"Experiment output already exists: {final_dir}")
    staging_dir = Path(tempfile.mkdtemp(prefix=".ddos-binary-stage-", dir=output_root))
    model_path = staging_dir / "model.joblib"
    best_key: tuple[float, float, str] | None = None
    best_name: str | None = None
    candidate_results = []
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    published = False
    try:
        for name, classifier, parameters in _candidate_classifiers(random_state, n_jobs):
            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", classifier),
            ])
            fit_started = time.perf_counter()
            pipeline.fit(
                x_train,
                y_train,
                classifier__sample_weight=sample_weights,
            )
            fit_seconds = time.perf_counter() - fit_started
            classes = [str(value) for value in pipeline.classes_]
            probabilities = pipeline.predict_proba(x_validation)
            metrics = _evaluate_predictions(
                y_validation,
                probabilities,
                classes,
                raw_validation_labels,
            )
            metrics["fit_seconds"] = round(fit_seconds, 3)
            candidate_results.append({
                "name": name,
                "parameters": parameters,
                "validation": metrics,
            })

            key = (-metrics["f1"], -metrics["average_precision"], name)
            logging.info(
                "%s validation F1=%.4f AP=%.4f in %.1fs",
                name,
                metrics["f1"],
                metrics["average_precision"],
                fit_seconds,
            )
            if best_key is None or key < best_key:
                dump(pipeline, model_path, compress=3)
                best_key = key
                best_name = name
            del pipeline, classifier, probabilities
            gc.collect()

        if best_name is None:
            raise DatasetManagerError("No candidate model completed")

        model_digest = file_sha256(model_path)
        train_raw_counts = _counts(raw_labels[train_indices])
        validation_raw_counts = _counts(raw_labels[validation_indices])
        metrics_document = {
            "status": "development_validation_only",
            "independent_test": False,
            "previously_used_external_test_partition": True,
            "dataset_id": DATASET_ID,
            "model_sha256": model_digest,
            "registered_dataset_role": "test",
            "rows_scanned": sampled["rows_scanned"],
            "raw_label_counts": sampled["raw_label_counts"],
            "rows_by_file": sampled["rows_by_file"],
            "sample_counts_by_label": sampled["sample_counts"],
            "train_counts_by_raw_label": train_raw_counts,
            "validation_counts_by_raw_label": validation_raw_counts,
            "train_counts_by_binary_class": _counts(y_train),
            "validation_counts_by_binary_class": _counts(y_validation),
            "all_invalid_feature_rows_skipped": sampled["all_invalid_feature_rows_skipped"],
            "nonfinite_feature_cells_coerced_to_nan": (
                sampled["nonfinite_feature_cells_coerced_to_nan"]
            ),
            "split": {
                "method": "stratified 80/20 by raw label family",
                "random_state": random_state,
                "train_rows": int(len(train_indices)),
                "validation_rows": int(len(validation_indices)),
            },
            "selection": {
                "selected_model": best_name,
                "rule": "highest validation F1, then average precision, then model name",
                "threshold": 0.5,
            },
            "candidates": candidate_results,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "disclaimer": (
                "CSV-01-12 was previously used as an external evaluation partition and is "
                "repurposed here only for development and validation. These metrics are not "
                "independent test or production performance results. Matching feature names "
                "and order does not establish feature-unit or extractor semantic equivalence "
                "with CIC-IDS2017 or live SOC traffic."
            ),
        }
        configuration = {
            "experiment_id": run_id,
            "task": "binary BENIGN vs MALICIOUS CIC-DDoS2019",
            "status": "development_validation_only",
            "independent_test": False,
            "dataset_id": DATASET_ID,
            "source_archive_sha256": integrity["archive_sha256"],
            "source_csv_sha256": integrity["files"],
            "model_sha256": model_digest,
            "registered_dataset_role": "test",
            "prior_external_evaluation_partition": True,
            "feature_count": len(feature_columns),
            "feature_columns_sha256": feature_hash,
            "feature_compatibility_scope": (
                "All ordered column names are present; feature-unit and extractor semantic "
                "equivalence with CIC-IDS2017 and live SOC traffic is unverified."
            ),
            "feature_imputation": "median, fit on training split only",
            "sample_caps": {
                "BENIGN": BENIGN_LIMIT,
                "per_ddos_family": ATTACK_FAMILY_LIMIT,
            },
            "sample_selection": (
                "bounded per-label uniform random priorities; no global row-signature set"
            ),
            "chunk_size": chunk_size,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "class_weighting": "balanced sample weights computed from training split",
            "candidate_parameters": {
                result["name"]: result["parameters"]
                for result in candidate_results
            },
            "selection_rule": "highest validation F1, then average precision, then model name",
            "decision_threshold": 0.5,
            "registry_modified": False,
            "live_detector_modified": False,
        }
        (staging_dir / "configuration.json").write_text(
            json.dumps(configuration, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging_dir / "validation_metrics.json").write_text(
            json.dumps(metrics_document, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging_dir / "feature_columns.json").write_text(
            json.dumps(feature_columns, indent=2) + "\n",
            encoding="utf-8",
        )
        staging_dir.rename(final_dir)
        published = True
    finally:
        if not published and staging_dir.exists():
            shutil.rmtree(staging_dir)

    return {
        "experiment_id": run_id,
        "experiment_dir": str(final_dir),
        "selected_model": best_name,
        "validation_metrics": next(
            item["validation"] for item in candidate_results if item["name"] == best_name
        ),
        "candidate_count": len(candidate_results),
        "rows_scanned": sampled["rows_scanned"],
        "sample_counts_by_label": sampled["sample_counts"],
        "status": "development_validation_only",
        "independent_test": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_experiment(chunk_size=args.chunk_size, n_jobs=args.n_jobs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
