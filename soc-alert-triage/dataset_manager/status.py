"""Read-only catalog views for the dashboard and CLI."""

from __future__ import annotations

from pathlib import Path

from dataset_manager.catalog import connect, initialize_store, rows


def read_status(store_dir: Path) -> dict:
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        baseline_rows = rows(connection, "SELECT * FROM active_baseline")
        return {
            "sources": rows(connection, "SELECT * FROM sources ORDER BY source_id"),
            "datasets": rows(connection, "SELECT * FROM datasets ORDER BY dataset_id"),
            "files": rows(
                connection,
                """
                SELECT dataset_id, relative_name, role, byte_size, sha256, row_count
                FROM dataset_files ORDER BY dataset_id, relative_name
                """
            ),
            "validations": rows(
                connection,
                """
                SELECT dataset_id, check_name, result, details, created_at
                FROM validations ORDER BY validation_id
                """
            ),
            "feature_maps": rows(
                connection,
                """
                SELECT dataset_id, source_column, decision, reason
                FROM feature_maps ORDER BY dataset_id, map_id
                """
            ),
            "experiments": rows(connection, "SELECT * FROM experiments ORDER BY created_at"),
            "metrics": rows(
                connection,
                """
                SELECT experiment_id, candidate, split_name, precision, recall, f1,
                       false_positive_rate, true_positives, false_positives,
                       false_negatives, true_negatives, used_for_selection
                FROM experiment_metrics ORDER BY metric_id
                """
            ),
            "model_versions": rows(connection, "SELECT * FROM model_versions ORDER BY version_id"),
            "promotions": rows(connection, "SELECT * FROM promotion_requests ORDER BY request_id"),
            "baseline": baseline_rows[0] if baseline_rows else None,
            "events": rows(connection, "SELECT * FROM events ORDER BY event_id DESC LIMIT 20"),
        }
    finally:
        connection.close()
