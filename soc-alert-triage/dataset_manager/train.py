"""Train experimental models. The held-out split is not read here."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.errors import DatasetManagerError
from dataset_manager.evaluate import binary_metrics, confusion_payload, evaluate_experiment
from dataset_manager.features import usable_columns
from dataset_manager.integrity import verify_registered_dataset_integrity
from dataset_manager.registry import source_by_id
from dataset_manager.splits import load_policy, load_split
from dataset_manager.storage import assert_inside_store, file_sha256
from dataset_manager.validate import latest_checks

SELECTION_FIELDS = {"name", "validation_f1", "validation_recall"}


def choose_candidate(scores: list[dict]) -> str:
    """Pick a model with validation F1, then validation recall. Test fields are rejected."""
    if not scores:
        raise DatasetManagerError("No validation scores were produced")
    for score in scores:
        unexpected = set(score) - SELECTION_FIELDS
        if unexpected:
            raise DatasetManagerError(
                "Model selection received non-validation fields: " + ", ".join(sorted(unexpected))
            )
    ordered = sorted(
        scores,
        key=lambda item: (-item["validation_f1"], -item["validation_recall"], item["name"]),
    )
    return ordered[0]["name"]


def _pipeline(n_estimators: int, min_samples_leaf: int, random_state: int, n_jobs: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=28,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=random_state,
        )),
    ])


def candidate_models(n_estimators: int, random_state: int, n_jobs: int) -> dict[str, Pipeline]:
    secondary_trees = max(2, n_estimators // 2)
    return {
        f"ExtraTrees-{n_estimators}-leaf2": _pipeline(n_estimators, 2, random_state, n_jobs),
        f"ExtraTrees-{secondary_trees}-leaf4": _pipeline(secondary_trees, 4, random_state, n_jobs),
    }


def _paths_for(connection, dataset_id: str, names: list[str]) -> list[Path]:
    rows = connection.execute(
        "SELECT relative_name, absolute_path, role FROM dataset_files WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchall()
    by_name = {row["relative_name"]: row for row in rows}
    paths = []
    for name in names:
        if name not in by_name:
            raise DatasetManagerError(f"Missing split file: {name}")
        if by_name[name]["role"] == "test":
            raise DatasetManagerError(f"Refusing to fit on test file {name}")
        paths.append(Path(by_name[name]["absolute_path"]))
    return paths


def train_experiment(
    store_dir: Path,
    dataset_id: str,
    *,
    n_estimators: int = 20,
    per_class_limit: int = 2000,
    validation_per_class_limit: int | None = None,
    random_state: int = 42,
    n_jobs: int = 1,
) -> dict:
    """Fit candidate models on train and select on validation only."""
    initialize_store(store_dir)
    if n_estimators <= 0:
        raise DatasetManagerError("n_estimators must be positive")
    checks = latest_checks(store_dir, dataset_id)
    for check_name in ("license", "schema", "labels", "quality"):
        if checks.get(check_name) != "pass":
            raise DatasetManagerError(f"{dataset_id} cannot train until {check_name} passes")
    feature_columns = usable_columns(store_dir, dataset_id)
    connection = connect(store_dir)
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if dataset is None:
            raise DatasetManagerError(f"Unknown dataset: {dataset_id}")
        spec = source_by_id(dataset["source_id"])
        policy = load_policy(connection, dataset_id)
        if not policy["train"] or not policy["validation"] or not policy["test"]:
            raise DatasetManagerError(
                "Training requires a train split, a validation split, and a held-out test split"
            )
        if set(policy["test"]).intersection(policy["train"] + policy["validation"]):
            raise DatasetManagerError("Test files overlap training or validation")
        train_paths = _paths_for(connection, dataset_id, policy["train"])
        validation_paths = _paths_for(connection, dataset_id, policy["validation"])
        verify_registered_dataset_integrity(store_dir, dataset_id)
        experiment_id = "exp-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid4().hex[:8]
        artifact_dir = assert_inside_store(
            Path(store_dir) / "experiments" / experiment_id,
            store_dir,
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        train_x, train_y, train_signatures, train_duplicates, train_empty = load_split(
            train_paths, feature_columns, spec.label_column, per_class_limit, set()
        )
        validation_x, validation_y, seen_signatures, validation_duplicates, validation_empty = load_split(
            validation_paths,
            feature_columns,
            spec.label_column,
            validation_per_class_limit,
            train_signatures,
        )
        if train_x.empty or validation_x.empty:
            raise DatasetManagerError("Train and validation splits need at least one labelled row")
        if train_y.nunique() < 2:
            raise DatasetManagerError("Training needs at least two classes")
        kept_columns = [column for column in feature_columns if train_x[column].notna().any()]
        dropped_columns = [column for column in feature_columns if column not in kept_columns]
        train_x = train_x.loc[:, kept_columns]
        validation_x = validation_x.reindex(columns=kept_columns)
        scores = []
        fitted = {}
        validation_reports = {}
        for name, model in candidate_models(n_estimators, random_state, n_jobs).items():
            model.fit(train_x, train_y)
            predictions = pd.Series(model.predict(validation_x), index=validation_y.index)
            metrics = binary_metrics(validation_y, predictions)
            validation_reports[name] = (metrics, confusion_payload(validation_y, predictions))
            scores.append({
                "name": name,
                "validation_f1": metrics["f1"],
                "validation_recall": metrics["recall"],
            })
            fitted[name] = model
        selected = choose_candidate(scores)
        from joblib import dump

        model_path = assert_inside_store(artifact_dir / "model.joblib", store_dir)
        dump(fitted[selected], model_path)
        feature_path = assert_inside_store(artifact_dir / "features.json", store_dir)
        feature_path.write_text(json.dumps(kept_columns), encoding="utf-8")
        signature_path = assert_inside_store(artifact_dir / "seen_signatures.txt", store_dir)
        signature_path.write_text("\n".join(sorted(seen_signatures)) + "\n", encoding="utf-8")
        split_path = assert_inside_store(artifact_dir / "split.json", store_dir)
        split_path.write_text(json.dumps({
            "train": policy["train"],
            "validation": policy["validation"],
            "test": policy["test"],
            "protected_test_excluded_from_training": True,
            "test_opened_during_training": False,
        }, indent=2), encoding="utf-8")
        parameters = {
            "n_estimators": n_estimators,
            "per_class_limit": per_class_limit,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "selection": "validation_f1",
            "selected_candidate": selected,
            "dropped_empty_columns": dropped_columns,
            "duplicate_rows": {
                "train": train_duplicates,
                "validation": validation_duplicates,
            },
            "empty_label_rows": train_empty + validation_empty,
            "candidates": scores,
        }
        connection.execute(
            """
            INSERT INTO experiments (
                experiment_id, dataset_id, algorithm, parameters_json, status,
                artifact_dir, selected_by, created_at
            ) VALUES (?, ?, ?, ?, 'trained', ?, 'validation_f1', ?)
            """,
            (
                experiment_id,
                dataset_id,
                selected,
                json.dumps(parameters),
                str(artifact_dir),
                utc_now(),
            ),
        )
        for name, (metrics, matrix) in validation_reports.items():
            from dataset_manager.evaluate import _insert_metric

            _insert_metric(connection, experiment_id, name, "validation", metrics, matrix, 1)
        digest = file_sha256(model_path)
        connection.execute(
            """
            INSERT INTO model_versions (
                experiment_id, artifact_path, sha256, feature_map_dataset_id, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (experiment_id, str(model_path), digest, dataset_id, utc_now()),
        )
        add_event(connection, "train", f"{experiment_id} selected {selected}")
        connection.commit()
    finally:
        connection.close()

    return {
        "experiment_id": experiment_id,
        "selected_candidate": selected,
        "model_sha256": digest,
        "artifact_dir": str(artifact_dir),
        "test_metrics": None,
        "test_evaluated": False,
    }
