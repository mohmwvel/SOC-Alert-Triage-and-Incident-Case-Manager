"""License, schema, label, duplicate, and quality checks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dataset_manager.catalog import add_event, connect, initialize_store, utc_now
from dataset_manager.errors import DatasetManagerError
from dataset_manager.features import normalise_name
from dataset_manager.registry import source_by_id
from dataset_manager.splits import record_signature


def license_result(license_name: str, allowed_use: str) -> tuple[str, str]:
    if license_name.strip() and "research" in allowed_use.lower():
        return "pass", license_name
    return "fail", "License is missing or does not allow research use"


def _record(connection, dataset_id: str, check_name: str, result: str, details: str) -> None:
    connection.execute(
        """
        INSERT INTO validations (dataset_id, check_name, result, details, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (dataset_id, check_name, result, details, utc_now()),
    )


def _stream_label_inventory(files, spec, chunksize: int = 100_000) -> dict:
    counts: dict[str, int] = {}
    rows_by_file: dict[str, int] = {}
    total_rows = 0
    empty_labels = 0
    for file_row in files:
        path = Path(file_row["absolute_path"])
        header = pd.read_csv(path, dtype=str, nrows=0, low_memory=False)
        header.columns = [str(column).strip() for column in header.columns]
        label_name = _find_column(header.columns, spec.label_column)
        if label_name is None:
            raise DatasetManagerError(
                f"{file_row['relative_name']} is missing {spec.label_column}"
            )
        file_rows = 0
        for chunk in pd.read_csv(
            path,
            dtype=str,
            usecols=lambda column: normalise_name(column) == normalise_name(label_name),
            chunksize=chunksize,
            low_memory=False,
        ):
            actual_label_name = chunk.columns[0]
            labels = chunk[actual_label_name].fillna("").map(
                lambda value: str(value).strip()
            )
            empty_labels += int(labels.eq("").sum())
            file_rows += len(labels)
            for label, count in labels.value_counts().items():
                counts[str(label)] = counts.get(str(label), 0) + int(count)
        rows_by_file[file_row["relative_name"]] = file_rows
        total_rows += file_rows
    return {
        "total_rows": total_rows,
        "empty_labels": empty_labels,
        "counts": counts,
        "rows_by_file": rows_by_file,
    }


def validate_dataset(
    store_dir: Path,
    dataset_id: str,
    sample_rows_per_file: int | None = 10_000,
) -> dict:
    """Run the quality checks and append one row per check to the catalog."""
    initialize_store(store_dir)
    connection = connect(store_dir)
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if dataset is None:
            raise DatasetManagerError(f"Unknown dataset: {dataset_id}")
        spec = source_by_id(dataset["source_id"])
        license_status, license_detail = license_result(spec.license_name, spec.allowed_use)
        _record(connection, dataset_id, "license", license_status, license_detail)
        connection.execute(
            "UPDATE datasets SET license_decision = ? WHERE dataset_id = ?",
            (license_status, dataset_id),
        )

        files = connection.execute(
            "SELECT * FROM dataset_files WHERE dataset_id = ? ORDER BY relative_name",
            (dataset_id,),
        ).fetchall()
        if not files:
            _record(connection, dataset_id, "schema", "fail", "No files are registered")
            _record(connection, dataset_id, "labels", "fail", "No files are registered")
            _record(connection, dataset_id, "duplicates", "fail", "No files are registered")
            _record(connection, dataset_id, "quality", "fail", "No files are registered")
            connection.execute(
                "UPDATE datasets SET status = ? WHERE dataset_id = ?",
                ("validation_failed", dataset_id),
            )
            connection.commit()
            return {"dataset_id": dataset_id, "status": "validation_failed"}

        signatures: set[str] = set()
        duplicate_count = 0
        row_count = 0
        empty_labels = 0
        label_counts: dict[str, int] = {}
        inf_count = 0
        null_count = 0
        numeric_count = 0
        headers: list[set[str]] = []
        missing_required: list[str] = []

        for file_row in files:
            path = Path(file_row["absolute_path"])
            file_rows = 0
            if not path.exists():
                missing_required.append(f"{file_row['relative_name']} is missing")
                continue
            reader_kwargs = {"dtype": str, "low_memory": False}
            if sample_rows_per_file is not None:
                reader = pd.read_csv(
                    path,
                    nrows=max(1, sample_rows_per_file),
                    **reader_kwargs,
                )
                chunks = [reader]
            else:
                chunks = pd.read_csv(
                    path,
                    chunksize=100_000,
                    engine="python",
                    **reader_kwargs,
                )
            for chunk in chunks:
                chunk.columns = [str(column).strip() for column in chunk.columns]
                headers.append(set(chunk.columns))
                label_name = _find_column(chunk.columns, spec.label_column)
                required_missing = [
                    column for column in spec.required_columns
                    if _find_column(chunk.columns, column) is None
                ]
                if required_missing:
                    missing_required.extend(required_missing)
                feature_columns = [
                    column for column in chunk.columns
                    if label_name is None or column != label_name
                ]
                numeric = chunk.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
                numeric = numeric.replace([float("inf"), float("-inf")], float("nan"))
                inf_count += int(chunk.reindex(columns=feature_columns).apply(
                    lambda series: series.astype(str).str.lower().isin(["inf", "-inf", "infinity"]).sum()
                ).sum())
                null_count += int(numeric.isna().sum().sum())
                numeric_count += int(numeric.notna().sum().sum())
                labels = (
                    chunk[label_name].fillna("").map(lambda value: str(value).strip())
                    if label_name else pd.Series([""] * len(chunk))
                )
                for index in chunk.index:
                    row_count += 1
                    file_rows += 1
                    label = labels.loc[index]
                    if not label:
                        empty_labels += 1
                        continue
                    label_counts[label] = label_counts.get(label, 0) + 1
                    signature = record_signature(numeric.loc[index], label)
                    if signature in signatures:
                        duplicate_count += 1
                    else:
                        signatures.add(signature)
            connection.execute(
                "UPDATE dataset_files SET row_count = ? WHERE file_id = ?",
                (file_rows, file_row["file_id"]),
            )

        schema_ok = not missing_required and headers and all(
            _find_column(header, spec.label_column) for header in headers
        )
        if len({frozenset(header) for header in headers}) > 1:
            schema_detail = "Files do not share one header"
            schema_ok = False
        elif missing_required:
            schema_detail = "Missing columns: " + ", ".join(sorted(set(missing_required)))
        else:
            schema_detail = f"{len(headers[0]) if headers else 0} columns"
        _record(connection, dataset_id, "schema", "pass" if schema_ok else "fail", schema_detail)

        sample_rows_checked = row_count
        full_label_inventory = None
        if spec.source_id == "cic-ddos2019":
            full_label_inventory = _stream_label_inventory(files, spec)
            row_count = full_label_inventory["total_rows"]
            empty_labels = full_label_inventory["empty_labels"]
            label_counts = full_label_inventory["counts"]
            for file_row in files:
                connection.execute(
                    "UPDATE dataset_files SET row_count = ? WHERE file_id = ?",
                    (
                        full_label_inventory["rows_by_file"][file_row["relative_name"]],
                        file_row["file_id"],
                    ),
                )
            _record(
                connection,
                dataset_id,
                "label_inventory",
                "pass" if row_count > 0 and empty_labels == 0 else "fail",
                json.dumps(full_label_inventory),
            )

        recognised = sum(label_counts.values())
        labels_ok = recognised > 0 and empty_labels < row_count
        if spec.source_id == "cic-ddos2019":
            labels_ok = recognised > 0 and empty_labels == 0
        _record(
            connection,
            dataset_id,
            "labels",
            "pass" if labels_ok else "fail",
            json.dumps({
                "counts": label_counts,
                "empty": empty_labels,
                "full_scan": spec.source_id == "cic-ddos2019",
            }),
        )
        _record(
            connection,
            dataset_id,
            "duplicates",
            "pass",
            json.dumps({
                "rows": row_count,
                "duplicate_rows_sampled": duplicate_count,
                "sample_rows_checked": sample_rows_checked,
            }),
        )
        quality_ok = numeric_count > 0 and schema_ok
        _record(
            connection,
            dataset_id,
            "quality",
            "pass" if quality_ok else "fail",
            json.dumps({
                "numeric_values": numeric_count,
                "null_values": null_count,
                "infinite_values": inf_count,
            }),
        )
        passed = license_status == "pass" and schema_ok and labels_ok and quality_ok
        status = "validated" if passed else "validation_failed"
        connection.execute(
            "UPDATE datasets SET status = ? WHERE dataset_id = ?",
            (status, dataset_id),
        )
        add_event(connection, "validate", f"{dataset_id} {status}")
        connection.commit()
        return {
            "dataset_id": dataset_id,
            "status": status,
            "rows": row_count,
            "duplicate_rows": duplicate_count,
            "empty_labels": empty_labels,
        }
    finally:
        connection.close()


def _find_column(columns, expected: str) -> str | None:
    target = normalise_name(expected)
    for column in columns:
        if normalise_name(column) == target:
            return column
    return None


def latest_checks(store_dir: Path, dataset_id: str) -> dict[str, str]:
    connection = connect(store_dir)
    try:
        found = connection.execute(
            """
            SELECT check_name, result FROM validations
            WHERE dataset_id = ?
            ORDER BY validation_id
            """,
            (dataset_id,),
        ).fetchall()
    finally:
        connection.close()
    latest: dict[str, str] = {}
    for row in found:
        latest[row["check_name"]] = row["result"]
    return latest
