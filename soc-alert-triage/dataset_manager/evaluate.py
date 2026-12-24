"""Held-out evaluation. Test metrics are stored and are not used for selection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.errors import DatasetManagerError
from dataset_manager.integrity import verify_registered_dataset_integrity
from dataset_manager.registry import source_by_id
from dataset_manager.splits import load_policy, load_split
from dataset_manager.storage import assert_inside_store


def binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Benign-versus-malicious counts. A prediction is malicious when it is not BENIGN."""
    actual_malicious = y_true.astype(str).ne("BENIGN")
    predicted_malicious = y_pred.astype(str).ne("BENIGN")
    true_positives = int((actual_malicious & predicted_malicious).sum())
    false_positives = int((~actual_malicious & predicted_malicious).sum())
    false_negatives = int((actual_malicious & ~predicted_malicious).sum())
    true_negatives = int((~actual_malicious & ~predicted_malicious).sum())
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    false_positive_rate = (
        false_positives / (false_positives + true_negatives)
        if false_positives + true_negatives else 0.0
    )
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
    }


def confusion_payload(y_true: pd.Series, y_pred: pd.Series) -> dict:
    labels = sorted(set(y_true.astype(str)) | set(y_pred.astype(str)))
    matrix = confusion_matrix(y_true.astype(str), y_pred.astype(str), labels=labels)
    binary_true = y_true.astype(str).map(lambda value: "BENIGN" if value == "BENIGN" else "MALICIOUS")
    binary_pred = y_pred.astype(str).map(lambda value: "BENIGN" if value == "BENIGN" else "MALICIOUS")
    binary_labels = ["BENIGN", "MALICIOUS"]
    binary_matrix = confusion_matrix(binary_true, binary_pred, labels=binary_labels)
    return {
        "multiclass": {"labels": labels, "matrix": matrix.tolist()},
        "binary": {"labels": binary_labels, "matrix": binary_matrix.tolist()},
    }


def per_attack_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Per-category precision, recall, F1 and support for categories present in data."""
    labels = sorted(
        set(y_true.astype(str)) | set(y_pred.astype(str)),
        key=str,
    )
    labels = [label for label in labels if label not in ("BENIGN", "Unsupported")]
    if not labels:
        return {}
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true.astype(str),
        y_pred.astype(str),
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


def _insert_metric(connection, experiment_id: str, candidate: str, split_name: str, metrics: dict, matrix: dict, used_for_selection: int) -> None:
    connection.execute(
        """
        INSERT INTO experiment_metrics (
            experiment_id, candidate, split_name, precision, recall, f1,
            false_positive_rate, true_positives, false_positives,
            false_negatives, true_negatives, confusion_matrix_json, used_for_selection
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            experiment_id,
            candidate,
            split_name,
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["false_positive_rate"],
            metrics["true_positives"],
            metrics["false_positives"],
            metrics["false_negatives"],
            metrics["true_negatives"],
            json.dumps(matrix),
            used_for_selection,
        ),
    )


def evaluate_experiment(store_dir: Path, experiment_id: str) -> dict:
    """Score a saved model on the held-out test files exactly once."""
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        experiment = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise DatasetManagerError(f"Unknown experiment: {experiment_id}")
        artifact_dir = assert_inside_store(Path(experiment["artifact_dir"]), store_dir)
        report_path = assert_inside_store(artifact_dir / "metrics.json", store_dir)
        if experiment["status"] == "evaluated" or report_path.exists():
            raise DatasetManagerError(
                f"Experiment {experiment_id} has already been evaluated or reserved "
                "for the held-out test set. Refusing to re-evaluate or overwrite metrics.json."
            )
        model_path = artifact_dir / "model.joblib"
        feature_path = artifact_dir / "features.json"
        signature_path = artifact_dir / "seen_signatures.txt"
        if not model_path.exists() or not feature_path.exists():
            raise DatasetManagerError("Experiment artifacts are incomplete")
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (experiment["dataset_id"],),
        ).fetchone()
        spec = source_by_id(dataset["source_id"])
        policy = load_policy(connection, experiment["dataset_id"])
        if not policy["test"]:
            raise DatasetManagerError("The split has no held-out test files")
        file_rows = connection.execute(
            "SELECT relative_name, absolute_path, role FROM dataset_files WHERE dataset_id = ?",
            (experiment["dataset_id"],),
        ).fetchall()
        by_name = {row["relative_name"]: Path(row["absolute_path"]) for row in file_rows}
        test_paths = []
        for name in policy["test"]:
            if name not in by_name:
                raise DatasetManagerError(f"Missing test file: {name}")
            if file_rows and name in {row["relative_name"] for row in file_rows if row["role"] in {"train", "validation"}}:
                raise DatasetManagerError(f"Test file {name} is also registered for fitting")
            test_paths.append(by_name[name])
        verify_registered_dataset_integrity(store_dir, experiment["dataset_id"])
        feature_columns = json.loads(feature_path.read_text(encoding="utf-8"))
        exclude = set()
        if signature_path.exists():
            exclude = {
                line.strip() for line in signature_path.read_text(encoding="utf-8").splitlines() if line.strip()
            }
        from joblib import load

        model = load(model_path)
        try:
            with report_path.open("x", encoding="utf-8") as reservation:
                json.dump(
                    {
                        "status": "evaluation_started",
                        "experiment_id": experiment_id,
                        "recorded_at": utc_now(),
                    },
                    reservation,
                )
        except FileExistsError as err:
            raise DatasetManagerError(
                f"Experiment {experiment_id} has already been evaluated or reserved "
                "for the held-out test set. Refusing to re-evaluate or overwrite metrics.json."
            ) from err
        features, targets, _, duplicate_count, empty_labels = load_split(
            test_paths,
            feature_columns,
            spec.label_column,
            None,
            exclude,
        )
        if features.empty:
            connection.execute(
                "UPDATE experiments SET status = ? WHERE experiment_id = ?",
                ("evaluate_failed", experiment_id),
            )
            add_event(connection, "evaluate_failed", f"{experiment_id} produced no held-out rows")
            connection.commit()
            raise DatasetManagerError("Held-out split produced no rows after duplicate removal")
        predictions = pd.Series(model.predict(features), index=targets.index).astype(str)
        metrics = binary_metrics(targets, predictions)
        matrix = confusion_payload(targets, predictions)
        per_attack = per_attack_metrics(targets, predictions)
        parameters = json.loads(experiment["parameters_json"])
        candidate = parameters.get("selected_candidate", experiment["algorithm"])
        _insert_metric(connection, experiment_id, candidate, "test", metrics, matrix, 0)
        report = {
            "experiment_id": experiment_id,
            "split": "test",
            "used_for_selection": False,
            "duplicate_rows_removed": duplicate_count,
            "empty_label_rows": empty_labels,
            "metrics": metrics,
            "confusion_matrix": matrix,
            "per_attack_metrics": per_attack,
            "recorded_at": utc_now(),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        connection.execute(
            "UPDATE experiments SET status = ? WHERE experiment_id = ?",
            ("evaluated", experiment_id),
        )
        add_event(connection, "evaluate", f"{experiment_id} test f1={metrics['f1']:.4f}")
        connection.commit()
        return report
    finally:
        connection.close()
