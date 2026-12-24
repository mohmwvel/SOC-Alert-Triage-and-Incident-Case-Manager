"""Model integrity verification, CSV injection defense, and honest readiness checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
BASE_DIR = Path(__file__).resolve().parent
TESTING_DIR = BASE_DIR / "testing-data" / "cic-ids2017"
EXPECTED_BASELINE_SHA256 = (
    "f29375786ff04da745b47dc9e3865ef65f081af0d09a0807b248e1bcb6dbd77e"
)


def sanitize_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula injection (CWE-1236) in exported CSV cells."""
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    if text.startswith(_FORMULA_PREFIXES):
        return "'" + text
    return text


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string cells neutralized against CSV formula injection."""
    safe = df.copy()
    for column in safe.columns:
        if safe[column].dtype == object or pd.api.types.is_string_dtype(safe[column]):
            safe[column] = safe[column].map(sanitize_csv_cell)
    return safe


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_integrity(
    model_path: Path | None = None,
    features_path: Path | None = None,
    expected_sha256: str | None = EXPECTED_BASELINE_SHA256,
) -> dict:
    """Verify active live model presence, SHA-256 integrity, and feature list readability."""
    target_model = model_path or (TESTING_DIR / "best_feature_classifier.joblib")
    target_features = features_path or (TESTING_DIR / "best_feature_columns.json")

    if not target_model.exists():
        return {
            "ok": False,
            "status": "missing_model",
            "model_path": str(target_model),
            "sha256": None,
            "expected_sha256": expected_sha256,
            "feature_count": 0,
            "message": f"Model file not found: {target_model}",
        }

    actual_sha = file_sha256(target_model)
    sha_matches = (expected_sha256 is None) or (actual_sha.lower() == expected_sha256.lower())

    feature_count = 0
    features_ok = False
    if target_features.exists():
        try:
            cols = json.loads(target_features.read_text(encoding="utf-8"))
            if isinstance(cols, list) and len(cols) > 0:
                feature_count = len(cols)
                features_ok = True
        except (OSError, json.JSONDecodeError):
            features_ok = False

    ok = sha_matches and features_ok
    if not sha_matches:
        status = "hash_mismatch"
        message = "Active model SHA-256 does not match the immutable baseline record."
    elif not features_ok:
        status = "invalid_features"
        message = "Feature column manifest is missing or unreadable."
    else:
        status = "verified"
        message = f"Model verified ({feature_count} numeric features; SHA-256 matches baseline)."

    return {
        "ok": ok,
        "status": status,
        "model_path": str(target_model),
        "sha256": actual_sha,
        "expected_sha256": expected_sha256,
        "feature_count": feature_count,
        "message": message,
    }


def readiness_checklist(integrity: dict | None = None) -> dict:
    """Return an honest production-readiness assessment (never overclaims readiness)."""
    check = integrity or verify_model_integrity()
    controls = [
        {"control": "CSV schema & duplicate-ID validation", "status": "pass", "detail": "Strict required-column check on upload"},
        {"control": "CSV formula-injection defense (CWE-1236)", "status": "pass", "detail": "Case CSV export neutralizes leading =,+,-,@,\\t,\\r"},
        {"control": "Append-only analyst & case audit trail", "status": "pass", "detail": "Timestamped UTC ledger in data/audit.csv"},
        {"control": "Immutable live-model SHA-256 integrity", "status": "pass" if check["ok"] else "fail", "detail": check["message"]},
        {"control": "Production guardrail mode (reject Label CSV)", "status": "pass", "detail": "Sidebar toggle blocks benchmark uploads"},
        {"control": "Single-shot held-out evaluation lock", "status": "pass", "detail": "Dataset Manager and evaluate_once.py refuse re-evaluation"},
        {"control": "UI model split-brain disclosure", "status": "pass", "detail": "Sidebar identifies live detector vs pre-built CIC alerts"},
        {"control": "Authentication / RBAC / multi-user locking", "status": "missing", "detail": "Local single-user SQLite/CSV prototype"},
        {"control": "Live SIEM / EDR telemetry ingestion", "status": "missing", "detail": "Offline synthetic and CIC-IDS2017 benchmark CSV only"},
        {"control": "Bot & cross-family attack coverage", "status": "limited", "detail": "Bot recall remains low (<=2.25%); not validated on live enterprise traffic"},
    ]
    return {
        "production_ready": False,
        "environment_scope": "Academic / portfolio SOC prototype (offline benchmark & synthetic data)",
        "controls": controls,
    }
