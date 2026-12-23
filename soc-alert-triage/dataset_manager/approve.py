"""Approval records. Approving a model does not install it."""

from __future__ import annotations

from pathlib import Path

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.errors import DatasetManagerError
from dataset_manager.storage import assert_inside_store


def request_approval(store_dir: Path, experiment_id: str) -> dict:
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        experiment = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise DatasetManagerError(f"Unknown experiment: {experiment_id}")
        if experiment["status"] != "evaluated":
            raise DatasetManagerError("Only an evaluated experiment can be submitted for approval")
        existing = connection.execute(
            """
            SELECT * FROM promotion_requests
            WHERE experiment_id = ? AND decision IN ('pending', 'approved')
            ORDER BY request_id DESC LIMIT 1
            """,
            (experiment_id,),
        ).fetchone()
        if existing is not None:
            return dict(existing)
        connection.execute(
            """
            INSERT INTO promotion_requests (experiment_id, decision, requested_at, decided_at)
            VALUES (?, 'pending', ?, NULL)
            """,
            (experiment_id, utc_now()),
        )
        add_event(connection, "approval_requested", experiment_id)
        connection.commit()
        row = connection.execute(
            "SELECT * FROM promotion_requests WHERE experiment_id = ? ORDER BY request_id DESC LIMIT 1",
            (experiment_id,),
        ).fetchone()
        return dict(row)
    finally:
        connection.close()


def approve(store_dir: Path, experiment_id: str) -> dict:
    """Mark a pending request approved. The live detector is not replaced."""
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
        model_path = artifact_dir / "model.joblib"
        if not model_path.exists():
            raise DatasetManagerError("The experimental model file is missing")
        pending = connection.execute(
            """
            SELECT * FROM promotion_requests
            WHERE experiment_id = ? AND decision = 'pending'
            ORDER BY request_id DESC LIMIT 1
            """,
            (experiment_id,),
        ).fetchone()
        if pending is None:
            raise DatasetManagerError("Approval requires a pending request")
        decided = utc_now()
        connection.execute(
            """
            UPDATE promotion_requests
            SET decision = 'approved', decided_at = ?
            WHERE request_id = ?
            """,
            (decided, pending["request_id"]),
        )
        add_event(
            connection,
            "approved_not_installed",
            f"{experiment_id} remains experimental at {model_path}",
        )
        connection.commit()
        return {
            "experiment_id": experiment_id,
            "decision": "approved",
            "installed": False,
            "artifact_path": str(model_path),
        }
    finally:
        connection.close()
