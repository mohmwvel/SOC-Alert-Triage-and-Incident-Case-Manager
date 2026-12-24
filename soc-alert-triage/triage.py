"""Helper functions for the SOC Alert Triage and Incident Case Manager.

All data used with this tool is synthetic.
"""

from pathlib import Path
from datetime import datetime, timezone
import logging

import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent
ALERTS_FILE = BASE_DIR / "data" / "alerts.csv"
REVIEWS_FILE = BASE_DIR / "data" / "reviews.csv"
CASES_FILE = BASE_DIR / "data" / "cases.csv"
AUDIT_FILE = BASE_DIR / "data" / "audit.csv"

REQUIRED_COLUMNS = [
    "alert_id", "timestamp", "source", "username", "host",
    "source_ip", "event_type", "description", "severity_hint",
]

DECISIONS = ["Not reviewed", "Needs Review", "True Positive", "False Positive"]
ESCALATION_STATUSES = ["Not escalated", "Escalated", "Closed"]
CASE_STATUSES = ["Open", "In progress", "Closed"]
CASE_COLUMNS = ["case_id", "title", "owner", "status", "alert_ids"]
MITRE_BY_CATEGORY = {
    "DDoS": ("T1498", "Network Denial of Service"),
    "DoS": ("T1499", "Endpoint Denial of Service"),
    "Brute Force": ("T1110", "Brute Force"),
    "Port Scan": ("T1046", "Network Service Discovery"),
    "Bot": ("T1583", "Acquire Infrastructure"),
    "Web Attack": ("T1190", "Exploit Public-Facing Application"),
    "Infiltration": ("T1190", "Exploit Public-Facing Application"),
    "Heartbleed": ("T1190", "Exploit Public-Facing Application"),
}
SEVERITY_POINTS = {"high": 60, "medium": 35, "low": 15}
CIC_CATEGORY_RULES = {
    "DDoS": ("DDoS",),
    "DoS": ("DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"),
    "Brute Force": ("FTP-Patator", "SSH-Patator"),
    "Port Scan": ("PortScan",),
    "Bot": ("Bot",),
    "Web Attack": ("Web Attack",),
    "Infiltration": ("Infiltration",),
    "Heartbleed": ("Heartbleed",),
}

CIC_CATEGORY_SEVERITY = {
    "DDoS": "high",
    "DoS": "high",
    "Brute Force": "medium",
    "Port Scan": "medium",
    "Bot": "medium",
    "Web Attack": "high",
    "Infiltration": "high",
    "Heartbleed": "high",
}


def cic_category_for_label(label):
    """Map a CIC-IDS2017 Label to a supported SOC attack category."""
    normalised = str(label).strip()
    if normalised.lower() == "benign":
        return None
    if normalised.startswith("Web Attack"):
        return "Web Attack"
    for category, labels in CIC_CATEGORY_RULES.items():
        if normalised in labels:
            return category
    return None


def cic_severity_for_category(category):
    """Assign a transparent SOC severity hint to a predicted CIC category."""
    return CIC_CATEGORY_SEVERITY.get(str(category), "low")


def explain_flow(row, model, feature_columns):
    """Explain a prediction using the model's important numeric flow features."""
    classifier = model.named_steps.get("classifier")
    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        return "No model feature explanation is available."

    ranked = sorted(
        zip(feature_columns, importances),
        key=lambda item: item[1],
        reverse=True,
    )[:3]
    parts = []
    for feature, importance in ranked:
        value = pd.to_numeric(pd.Series([row.get(feature, "")]), errors="coerce").iloc[0]
        display = "missing" if pd.isna(value) else f"{value:g}"
        parts.append(f"{feature}={display}")
    return "Top model features: " + "; ".join(parts)


def _convert_cic_csv_dual_layer(path, budget="1pct"):
    """Score raw CIC-IDS2017 CSV using the optional experimental dual-layer detector."""
    from detector_service import (
        EXPERIMENTAL_DUAL_LAYER_ID,
        get_detector_spec,
        load_dual_layer_bundle,
        score_cic_chunk_dual_layer,
    )

    spec = get_detector_spec(EXPERIMENTAL_DUAL_LAYER_ID)
    bundle = load_dual_layer_bundle()
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    converted = []
    for chunk_number, chunk in enumerate(pd.read_csv(
        path, dtype=str, chunksize=100_000, low_memory=False
    ), start=1):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if "Label" not in chunk.columns:
            return None
        scored = score_cic_chunk_dual_layer(chunk, bundle, budget=budget)
        mask = scored["flagged"]
        if not mask.any():
            continue
        detected = chunk.loc[mask].copy()
        det_scored = scored.loc[mask]
        labels = detected["Label"].fillna("").map(str).map(str.strip)
        timestamp = detected["Timestamp"].fillna("") if "Timestamp" in detected.columns else pd.Series("", index=detected.index)
        source_ip = detected["Source IP"].fillna("unknown") if "Source IP" in detected.columns else pd.Series("unknown", index=detected.index)
        destination_port = detected["Destination Port"].fillna("unknown") if "Destination Port" in detected.columns else pd.Series("unknown", index=detected.index)
        alert_ids = [f"DUAL-{chunk_number * 100_000 + offset:08d}" for offset in range(len(detected))]

        converted.append(pd.DataFrame({
            "alert_id": alert_ids,
            "timestamp": timestamp.astype(str).str.strip(),
            "source": "CIC-IDS2017",
            "username": "unknown",
            "host": [
                f"Port {str(v).strip()}" if str(v).strip() and str(v).strip().lower() != "unknown" else "Unknown port"
                for v in destination_port.tolist()
            ],
            "source_ip": source_ip.astype(str).str.strip(),
            "event_type": det_scored["event_type"].tolist(),
            "description": [
                f"Dual-layer experimental alert ({reason}); destination port={str(p).strip()}"
                for reason, p in zip(det_scored["detection_reason"].tolist(), destination_port.tolist())
            ],
            "severity_hint": ["high" if (l1 >= 0.15) else "medium" for l1 in det_scored["layer1_score"].tolist()],
            "cic_original_label": labels.tolist(),
            "destination_port": destination_port.astype(str).str.strip(),
            "feature_explanation": det_scored["detection_reason"].tolist(),
            "mitre_technique_id": ["N/A"] * len(detected),
            "mitre_technique_name": ["Experimental Anomaly"] * len(detected),
            "detector": [spec.detector_id] * len(detected),
            "model_version": [spec.model_version] * len(detected),
            "detection_score": [round(float(s), 6) for s in det_scored["detection_score"].tolist()],
            "detection_threshold": det_scored["threshold_used"].tolist(),
            "detection_timestamp": [now_utc] * len(detected),
            "detection_reason": det_scored["detection_reason"].tolist(),
        }))
    if not converted:
        raise ValueError(
            "The experimental dual-layer detector generated no alerts for this CSV."
        )
    return pd.concat(converted, ignore_index=True)


def _convert_cic_csv_isoforest(path):
    """Score raw CIC-IDS2017 CSV using the optional benign-only anomaly detector."""
    from detector_service import (
        EXPERIMENTAL_ISOFOREST_ID,
        get_detector_spec,
        load_isoforest_bundle,
        score_cic_chunk_isoforest,
    )

    spec = get_detector_spec(EXPERIMENTAL_ISOFOREST_ID)
    bundle = load_isoforest_bundle()
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    converted = []
    for chunk_number, chunk in enumerate(pd.read_csv(
        path, dtype=str, chunksize=100_000, low_memory=False
    ), start=1):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if "Label" not in chunk.columns:
            return None

        scored = score_cic_chunk_isoforest(chunk, bundle)
        mask = scored["flagged"]
        if not mask.any():
            continue
        detected = chunk.loc[mask]
        det_scored = scored.loc[mask]
        labels = detected["Label"].fillna("").map(str).str.strip()
        timestamp = (
            detected["Timestamp"].fillna("")
            if "Timestamp" in detected.columns
            else pd.Series("", index=detected.index)
        )
        source_ip = (
            detected["Source IP"].fillna("unknown")
            if "Source IP" in detected.columns
            else pd.Series("unknown", index=detected.index)
        )
        destination_port = (
            detected["Destination Port"].fillna("unknown")
            if "Destination Port" in detected.columns
            else pd.Series("unknown", index=detected.index)
        )
        converted.append(pd.DataFrame({
            "alert_id": [
                f"ISO76-{chunk_number * 100_000 + offset:08d}"
                for offset in range(len(detected))
            ],
            "timestamp": timestamp.astype(str).str.strip(),
            "source": "CIC-IDS2017",
            "username": "unknown",
            "host": [
                f"Port {str(port).strip()}"
                if str(port).strip() and str(port).strip().lower() != "unknown"
                else "Unknown port"
                for port in destination_port.tolist()
            ],
            "source_ip": source_ip.astype(str).str.strip(),
            "event_type": det_scored["event_type"].tolist(),
            "description": [
                f"Experimental anomaly alert ({reason}); destination port={str(port).strip()}"
                for reason, port in zip(
                    det_scored["detection_reason"].tolist(),
                    destination_port.tolist(),
                )
            ],
            "severity_hint": ["medium"] * len(detected),
            "cic_original_label": labels.tolist(),
            "destination_port": destination_port.astype(str).str.strip(),
            "feature_explanation": det_scored["detection_reason"].tolist(),
            "mitre_technique_id": ["N/A"] * len(detected),
            "mitre_technique_name": ["Unclassified anomaly"] * len(detected),
            "detector": [spec.detector_id] * len(detected),
            "model_version": [spec.model_version] * len(detected),
            "detection_score": [
                round(float(score), 6)
                for score in det_scored["detection_score"].tolist()
            ],
            "detection_threshold": det_scored["threshold_used"].tolist(),
            "detection_timestamp": [now_utc] * len(detected),
            "detection_reason": det_scored["detection_reason"].tolist(),
        }))

    if not converted:
        raise ValueError(
            "The experimental IsolationForest generated no anomaly alerts for this CSV."
        )
    return pd.concat(converted, ignore_index=True)


def _convert_cic_csv(path, detector_id=None, dual_layer_budget="1pct"):
    """Convert raw CIC-IDS2017 CSV chunks into the existing SOC alert schema."""
    from detector_service import (
        DEFAULT_DETECTOR_ID,
        EXPERIMENTAL_DUAL_LAYER_ID,
        EXPERIMENTAL_ISOFOREST_ID,
        get_detector_spec,
    )

    chosen_detector = detector_id or DEFAULT_DETECTOR_ID
    if chosen_detector == EXPERIMENTAL_DUAL_LAYER_ID:
        return _convert_cic_csv_dual_layer(path, budget=dual_layer_budget)
    if chosen_detector == EXPERIMENTAL_ISOFOREST_ID:
        return _convert_cic_csv_isoforest(path)

    spec = get_detector_spec(DEFAULT_DETECTOR_ID)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    comparison_dir = BASE_DIR / "testing-data" / "cic-ids2017"
    model_path = comparison_dir / "best_feature_classifier.joblib"
    features_path = comparison_dir / "best_feature_columns.json"
    if not model_path.exists() or not features_path.exists():
        model_path = comparison_dir / "cic_feature_classifier.joblib"
        features_path = comparison_dir / "cic_feature_columns.json"
    if not model_path.exists() or not features_path.exists():
        raise ValueError(
            "A trained CIC feature model is not available. "
            "Run 'python cic_ids2017.py test --force' before uploading raw CIC CSV data."
        )

    from joblib import load

    model = load(model_path)
    feature_columns = json.loads(features_path.read_text(encoding="utf-8"))
    threshold_path = BASE_DIR / "testing-data" / "cic-ids2017" / "best_feature_thresholds.json"
    category_thresholds = {}
    if threshold_path.exists():
        try:
            category_thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            category_thresholds = {}
    converted = []
    for chunk_number, chunk in enumerate(pd.read_csv(
        path, dtype=str, chunksize=100_000, low_memory=False
    ), start=1):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        if "Label" not in chunk.columns:
            return None

        labels = chunk["Label"].fillna("").map(str).map(str.strip)
        features = chunk.reindex(columns=feature_columns).apply(
            pd.to_numeric, errors="coerce"
        ).replace([float("inf"), float("-inf")], float("nan"))
        predicted_names = model.predict(features)
        if hasattr(model, "predict_proba") and category_thresholds:
            probabilities = model.predict_proba(features)
            model_classes = list(model.classes_)
            tuned_names = []
            for position, base_name in enumerate(predicted_names):
                tuned_name = str(base_name)
                for category in ("DDoS", "Port Scan"):
                    threshold = float(category_thresholds.get(category, 1.0))
                    if category in model_classes:
                        category_index = model_classes.index(category)
                        if probabilities[position, category_index] >= threshold:
                            tuned_name = category
                            break
                tuned_names.append(tuned_name)
            predicted_names = tuned_names
        categories = pd.Series(
            [
                None if name in ("BENIGN", "Unsupported") else str(name)
                for name in predicted_names
            ],
            index=chunk.index,
            dtype=object,
        )
        detected = chunk.loc[categories.notna()].copy()
        if detected.empty:
            continue

        detected_labels = labels.loc[categories.notna()]
        detected_categories = categories.loc[categories.notna()]
        timestamp = detected["Timestamp"].fillna("") if "Timestamp" in detected.columns else pd.Series("", index=detected.index)
        source_ip = detected["Source IP"].fillna("unknown") if "Source IP" in detected.columns else pd.Series("unknown", index=detected.index)
        destination_ip = detected["Destination IP"].fillna("unknown") if "Destination IP" in detected.columns else pd.Series("unknown", index=detected.index)
        destination_port = detected["Destination Port"].fillna("unknown") if "Destination Port" in detected.columns else pd.Series("unknown", index=detected.index)

        alert_ids = []
        descriptions = []
        severities = []
        explanations = []
        for offset, ((_, row), label, category) in enumerate(
            zip(detected.iterrows(), detected_labels, detected_categories)
        ):
            record_number = chunk_number * 100_000 + offset
            alert_ids.append(f"CIC-{record_number:08d}")
            src_ip = str(source_ip.loc[row.name]).strip() if row.name in source_ip.index else "unknown"
            dst_ip = str(destination_ip.loc[row.name]).strip() if row.name in destination_ip.index else "unknown"
            dst_port = str(destination_port.loc[row.name]).strip() if row.name in destination_port.index else "unknown"
            descriptions.append(
                f"Feature-based CIC-IDS2017 detection predicted {category}; "
                f"destination port={dst_port}"
            )
            explanations.append(explain_flow(row, model, feature_columns))
            severities.append(cic_severity_for_category(category))

        converted.append(pd.DataFrame({
            "alert_id": alert_ids,
            "timestamp": timestamp.astype(str).str.strip(),
            "source": "CIC-IDS2017",
            "username": "unknown",
            "host": [
                f"Port {value.strip()}" if str(value).strip() and str(value).strip().lower() != "unknown" else "Unknown port"
                for value in destination_port.tolist()
            ],
            "source_ip": source_ip.astype(str).str.strip(),
            "event_type": detected_categories.tolist(),
            "description": descriptions,
            "severity_hint": severities,
            "cic_original_label": detected_labels.tolist(),
            "destination_port": destination_port.astype(str).str.strip(),
            "feature_explanation": explanations,
            "mitre_technique_id": [
                mitre_mapping(category)[0]
                for category in detected_categories.tolist()
            ],
            "mitre_technique_name": [
                mitre_mapping(category)[1]
                for category in detected_categories.tolist()
            ],
            "detector": [spec.detector_id] * len(detected),
            "model_version": [spec.model_version] * len(detected),
            "detection_score": ["predict_proba"] * len(detected),
            "detection_threshold": [json.dumps(category_thresholds) if category_thresholds else "model_default"] * len(detected),
            "detection_timestamp": [now_utc] * len(detected),
            "detection_reason": explanations,
        }))

    if not converted:
        raise ValueError(
            "The feature-based CIC detector generated no supported malicious alerts "
            "for this CSV."
        )
    return pd.concat(converted, ignore_index=True)


def _convert_cic_ddos2019_csv(path, chunk_size=100_000):
    """Convert CIC-DDoS2019 CSV chunks to SOC alerts using its binary model."""
    from detector_service import (
        EXPERIMENTAL_CIC_DDOS2019_ID,
        get_detector_spec,
        load_ddos2019_binary_bundle,
        score_cic_ddos2019_chunk,
    )

    if chunk_size < 1:
        raise ValueError("CIC-DDoS2019 chunk size must be positive")

    if hasattr(path, "seek"):
        path.seek(0)
    try:
        header = pd.read_csv(path, dtype=str, nrows=0, low_memory=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as err:
        raise ValueError(f"The CIC-DDoS2019 CSV header could not be read: {err}") from err
    normalized_columns = [str(column).strip() for column in header.columns]
    header.columns = normalized_columns
    duplicate_columns = sorted({
        column for column in normalized_columns if normalized_columns.count(column) > 1
    })
    if duplicate_columns:
        raise ValueError(
            "CIC-DDoS2019 CSV has duplicate normalized columns: "
            + ", ".join(duplicate_columns)
        )

    bundle = load_ddos2019_binary_bundle()
    missing_features = [
        feature for feature in bundle["features"] if feature not in header.columns
    ]
    if missing_features:
        raise ValueError(
            "CIC-DDoS2019 CSV is incompatible with the saved 78-feature model; "
            "missing: " + ", ".join(missing_features)
        )

    if hasattr(path, "seek"):
        path.seek(0)
    spec = get_detector_spec(EXPERIMENTAL_CIC_DDOS2019_ID)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    converted = []
    row_offset = 0
    invalid_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(
        path,
        dtype=str,
        chunksize=chunk_size,
        low_memory=False,
    ), start=1):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        scored = score_cic_ddos2019_chunk(chunk, bundle)
        invalid_rows += int((~scored["valid_features"]).sum())
        positive_positions = scored["flagged"].to_numpy().nonzero()[0]
        if len(positive_positions):
            detected = chunk.iloc[positive_positions].copy()
            detected_scores = scored.iloc[positive_positions]
            source_ip = (
                detected["Source IP"].fillna("unknown").astype(str).str.strip()
                if "Source IP" in detected.columns
                else pd.Series("unknown", index=detected.index)
            )
            destination_port = (
                detected["Destination Port"].fillna("unknown").astype(str).str.strip()
            )
            timestamps = (
                detected["Timestamp"].fillna("").astype(str).str.strip()
                if "Timestamp" in detected.columns
                else pd.Series("", index=detected.index)
            )
            labels = (
                detected["Label"].fillna("").astype(str).str.strip()
                if "Label" in detected.columns
                else pd.Series("", index=detected.index)
            )
            alert_ids = [
                f"DD19-{row_offset + int(position):012d}"
                for position in positive_positions
            ]
            reasons = [
                (
                    "Experimental CIC-DDoS2019 binary detector predicted MALICIOUS "
                    f"(score={float(score):.6f}, threshold={bundle['threshold']:.2f}); "
                    "not an attack-family classification"
                )
                for score in detected_scores["detection_score"].tolist()
            ]
            converted.append(pd.DataFrame({
                "alert_id": alert_ids,
                "timestamp": timestamps.to_numpy(),
                "source": "CIC-DDoS2019",
                "username": "unknown",
                "host": [
                    f"Port {port}" if port and port.lower() != "unknown" else "Unknown port"
                    for port in destination_port.tolist()
                ],
                "source_ip": source_ip.to_numpy(),
                "event_type": ["DDoS"] * len(detected),
                "description": reasons,
                "severity_hint": ["high"] * len(detected),
                "cic_original_label": labels.to_numpy(),
                "destination_port": destination_port.to_numpy(),
                "feature_explanation": reasons,
                "mitre_technique_id": ["T1498"] * len(detected),
                "mitre_technique_name": ["Network Denial of Service"] * len(detected),
                "detector": [spec.detector_id] * len(detected),
                "model_version": [spec.model_version] * len(detected),
                "detection_score": [
                    round(float(score), 6)
                    for score in detected_scores["detection_score"].tolist()
                ],
                "detection_threshold": [f"{bundle['threshold']:.2f}"] * len(detected),
                "detection_timestamp": [now_utc] * len(detected),
                "detection_reason": reasons,
            }))

        row_offset += len(chunk)
        if chunk_number % 20 == 0:
            logging.info(
                "CIC-DDoS2019 detector processed %s rows; %s alerts; %s invalid rows skipped",
                f"{row_offset:,}",
                f"{sum(len(frame) for frame in converted):,}",
                f"{invalid_rows:,}",
            )

    if invalid_rows:
        logging.warning(
            "CIC-DDoS2019 detector skipped %s rows with no usable feature values",
            f"{invalid_rows:,}",
        )
    if not converted:
        return pd.DataFrame(columns=[
            *REQUIRED_COLUMNS,
            "cic_original_label",
            "destination_port",
            "feature_explanation",
            "mitre_technique_id",
            "mitre_technique_name",
            "detector",
            "model_version",
            "detection_score",
            "detection_threshold",
            "detection_timestamp",
            "detection_reason",
        ])
    return pd.concat(converted, ignore_index=True)


# ---------- Alerts ----------

def load_alerts(
    path=ALERTS_FILE,
    detector_id=None,
    dual_layer_budget="1pct",
    dataset_id=None,
):
    """Read the alert file. Raise ValueError with a clear message if columns are missing."""
    try:
        probe = pd.read_csv(path, dtype=str, nrows=5, low_memory=False)
        probe.columns = [str(column).strip() for column in probe.columns]
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as err:
        raise ValueError(f"The CSV could not be read: {err}") from err

    from detector_service import (
        DEFAULT_DETECTOR_ID,
        DDOS2019_DATASET_ID,
        EXPERIMENTAL_CIC_DDOS2019_ID,
    )

    if dataset_id == DDOS2019_DATASET_ID:
        if detector_id not in (None, EXPERIMENTAL_CIC_DDOS2019_ID):
            raise ValueError(
                "CIC-DDoS2019 requires its registered experimental binary detector."
            )
        df = _convert_cic_ddos2019_csv(path)
    elif dataset_id is not None and dataset_id != "cic-ids2017":
        raise ValueError(f"Unknown dataset routing ID: {dataset_id}")
    elif detector_id == EXPERIMENTAL_CIC_DDOS2019_ID:
        raise ValueError(
            "The CIC-DDoS2019 detector requires explicit CIC-DDoS2019 dataset routing."
        )
    elif "Label" in probe.columns:
        if dataset_id == "cic-ids2017" and detector_id not in (
            None,
            DEFAULT_DETECTOR_ID,
        ):
            from detector_service import (
                EXPERIMENTAL_DUAL_LAYER_ID,
                EXPERIMENTAL_ISOFOREST_ID,
            )
            if detector_id not in (
                EXPERIMENTAL_DUAL_LAYER_ID,
                EXPERIMENTAL_ISOFOREST_ID,
            ):
                raise ValueError(
                    "Selected detector is incompatible with CIC-IDS2017 routing."
                )
        if hasattr(path, "seek"):
            path.seek(0)
        converted = _convert_cic_csv(
            path,
            detector_id=detector_id,
            dual_layer_budget=dual_layer_budget,
        )
        if converted is not None:
            df = converted
        else:
            raise ValueError("The CIC CSV is missing a Label column.")
    else:
        if hasattr(path, "seek"):
            path.seek(0)
        df = pd.read_csv(path, dtype=str).fillna("")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        found = ", ".join(str(column) for column in df.columns if column not in ("time", "problem"))
        raise ValueError(
            "The file is missing these columns: " + ", ".join(missing)
            + ". Found columns: " + found
            + ". Use a SOC alert CSV or a CIC-IDS2017 ML CSV."
        )
    if df["alert_id"].duplicated().any():
        duplicates = sorted(df.loc[df["alert_id"].duplicated(), "alert_id"].unique())
        raise ValueError("The file repeats these alert IDs: " + ", ".join(duplicates))
    if df["alert_id"].eq("").any():
        raise ValueError("The file contains an alert with a blank alert_id.")

    # "timestamp" keeps the original text. "time" is the readable version.
    df["time"] = pd.to_datetime(df["timestamp"].replace("", None), errors="coerce")
    df["problem"] = df.apply(find_problem, axis=1)
    return df


def find_problem(row):
    """Return a short note about a data problem in one alert, or an empty text."""
    if row["timestamp"] == "":
        return "No timestamp"
    if pd.isna(row["time"]):
        return "Timestamp cannot be read"
    if row["host"] == "":
        return "No host name"
    return ""


def filter_alerts(df, host="All", severity="All"):
    """Keep only the alerts that match the chosen host and severity."""
    result = df
    if host != "All":
        result = result[result["host"] == host]
    if severity != "All":
        result = result[result["severity_hint"] == severity]
    return result


def search_alerts(df, search_text=""):
    """Keep alerts whose text fields contain the search words."""
    words = str(search_text).strip().lower().split()
    if not words:
        return df
    text = df.apply(
        lambda row: " ".join("" if pd.isna(value) else str(value) for value in row),
        axis=1,
    ).str.lower()
    mask = text.apply(lambda value: all(word in value for word in words))
    return df[mask]


def calculate_priority(row):
    """Give an analyst a simple priority score from 0 to 100."""
    score = SEVERITY_POINTS.get(str(row.get("severity_hint", "")).lower(), 10)
    if row.get("problem"):
        score += 15
    if row.get("decision") in ("Needs Review", "Not reviewed"):
        score += 10
    return min(score, 100)


def add_priority(alerts, reviews=None):
    """Add a priority score and a plain-text priority label."""
    result = alerts.copy()
    if "decision" not in result.columns:
        result = add_reviews(result, reviews if reviews is not None else pd.DataFrame(
            columns=["alert_id", "decision", "note"]
        ))
    result["priority_score"] = result.apply(calculate_priority, axis=1)
    result["priority"] = pd.cut(
        result["priority_score"],
        bins=[-1, 39, 69, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return result


def mitre_mapping(category):
    """Return MITRE ATT&CK technique ID and name for a CIC category."""
    return MITRE_BY_CATEGORY.get(str(category), ("N/A", "Unmapped"))


def find_related_alerts(alert_row, alerts, limit=20):
    """Find likely related alerts by category, destination port or host."""
    candidates = alerts.copy()
    categories = candidates["event_type"] == alert_row["event_type"]
    candidates = candidates[categories]
    candidates = candidates[candidates["alert_id"] != alert_row["alert_id"]]
    if "destination_port" in candidates.columns:
        matching_port = candidates["destination_port"].astype(str).eq(
            str(alert_row.get("destination_port", ""))
        )
        port_matches = candidates[matching_port]
        if not port_matches.empty:
            candidates = port_matches
    return candidates.head(limit)


def build_data_quality_report(alerts):
    """Return missing, duplicate, invalid timestamp and severity-quality counts."""
    report = {
        "total_records": len(alerts),
        "missing_required_values": {},
        "duplicate_alert_ids": int(alerts["alert_id"].duplicated().sum()),
        "invalid_timestamp": int(alerts["time"].isna().sum()) if "time" in alerts.columns else len(alerts),
        "invalid_severity": int(
            ~alerts["severity_hint"].astype(str).str.lower().isin(["low", "medium", "high"]).sum()
        ) if "severity_hint" in alerts.columns else len(alerts),
        "records_with_data_problem": int((alerts["problem"] != "").sum()) if "problem" in alerts.columns else 0,
    }
    for column in REQUIRED_COLUMNS:
        if column in alerts.columns:
            report["missing_required_values"][column] = int(
                alerts[column].fillna("").astype(str).str.strip().eq("").sum()
            )
    return report


def evaluation_report_pdf(report):
    """Create a one-page PDF summary of a CIC evaluation report."""
    from io import BytesIO
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("CIC-IDS2017 SOC Evaluation Report", styles["Title"]),
        Paragraph(str(report.get("evaluation_method", "CIC-IDS2017 evaluation")), styles["Heading2"]),
        Spacer(1, 12),
    ]

    matrix = report.get("confusion_matrix", {})
    binary = report.get("binary_soc_metrics", matrix)
    story.append(Paragraph(
        "Binary SOC metrics:",
        styles["Heading3"],
    ))
    story.append(Paragraph(
        f"TP: {matrix.get('true_positives', binary.get('true_positives', 0))} | "
        f"FP: {matrix.get('false_positives', binary.get('false_positives', 0))} | "
        f"FN: {matrix.get('false_negatives', binary.get('false_negatives', 0))} | "
        f"TN: {matrix.get('true_negatives', binary.get('true_negatives', 0))}",
        styles["BodyText"],
    ))
    story.append(Paragraph(
        f"Precision: {binary.get('precision', 0):.2%} | "
        f"Recall: {binary.get('recall', report.get('detection_rate', 0)):.2%} | "
        f"F1: {binary.get('f1', 0):.2%} | "
        f"FPR: {binary.get('false_positive_rate', report.get('false_positive_rate', 0)):.2%}",
        styles["BodyText"],
    ))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Supported attack categories:",
        styles["Heading3"],
    ))
    for category, values in report.get("per_category", {}).items():
        story.append(Paragraph(
            f"{category}: alerts={values.get('alerts_generated', 0)}, "
            f"TP={values.get('true_positives', 0)}, "
            f"FP={values.get('false_positives', 0)}, "
            f"FN={values.get('false_negatives', 0)}",
            styles["BodyText"],
        ))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "CIC-IDS2017 testing data only. This report is not live production traffic.",
        styles["Italic"],
    ))
    document.build(story)
    return buffer.getvalue()


# ---------- Reviews (decision and note per alert) ----------

def load_reviews(path=REVIEWS_FILE):
    """Return saved analyst reviews. Empty table if none are saved yet."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["alert_id", "decision", "note", "escalation_status"])
    return pd.read_csv(path, dtype=str).fillna("")


def save_review(alert_id, decision, note, escalation_status="Not escalated", path=REVIEWS_FILE):
    """Save the analyst's decision and note. A newer review replaces an older one."""
    if decision not in DECISIONS:
        raise ValueError("Unknown decision: " + decision)
    if escalation_status not in ESCALATION_STATUSES:
        raise ValueError("Unknown escalation status: " + escalation_status)

    reviews = load_reviews(path)
    reviews = reviews[reviews["alert_id"] != alert_id]
    new_row = pd.DataFrame([{
        "alert_id": alert_id,
        "decision": decision,
        "note": note,
        "escalation_status": escalation_status,
    }])
    reviews = pd.concat([reviews, new_row], ignore_index=True)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(path, index=False)
    audit_path = Path(path).parent / "audit.csv"
    append_audit_event(
        alert_id,
        "review",
        decision,
        note,
        escalation_status,
        path=audit_path,
    )


def append_audit_event(
    alert_id,
    action,
    decision,
    note,
    escalation_status,
    path=AUDIT_FILE,
):
    """Append a timestamped analyst action; never overwrite earlier audit events."""
    audit = load_audit(path)
    event = pd.DataFrame([{
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alert_id": alert_id,
        "action": action,
        "decision": decision,
        "escalation_status": escalation_status,
        "note": note,
    }])
    audit = pd.concat([audit, event], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(path, index=False)


def load_audit(path=AUDIT_FILE):
    """Return analyst audit events in chronological append order."""
    if not Path(path).exists():
        return pd.DataFrame(columns=[
            "timestamp",
            "alert_id",
            "action",
            "decision",
            "escalation_status",
            "note",
        ])
    return pd.read_csv(path, dtype=str).fillna("")


def get_alert_audit(alert_id, path=AUDIT_FILE):
    """Return one alert's audit trail."""
    audit = load_audit(path)
    if audit.empty:
        return audit
    return audit[audit["alert_id"] == alert_id].sort_values("timestamp")


def append_case_audit(case_id, action, details, path=AUDIT_FILE):
    """Append a timestamped case lifecycle event to the shared audit ledger."""
    append_audit_event(
        case_id,
        action,
        "Case",
        details,
        "Not escalated",
        path=path,
    )


def get_case_audit(case_id, path=AUDIT_FILE):
    audit = load_audit(path)
    if audit.empty:
        return audit
    return audit[audit["alert_id"] == case_id].sort_values("timestamp")


def add_reviews(alerts, reviews):
    """Attach the saved decision and note to each alert. Alerts without a review show 'Not reviewed'."""
    merged = alerts.merge(reviews, on="alert_id", how="left")
    merged["decision"] = merged["decision"].fillna("Not reviewed")
    merged["note"] = merged["note"].fillna("")
    if "escalation_status" in merged.columns:
        merged["escalation_status"] = merged["escalation_status"].fillna("Not escalated")
    else:
        merged["escalation_status"] = "Not escalated"
    return merged


# ---------- Cases ----------

CASE_ALERT_OPTION_LIMIT = 500


def selectable_case_alert_ids(alert_ids, excluded_alert_ids=()):
    """Keep Streamlit case selectors small enough to remain responsive."""
    excluded = set(excluded_alert_ids)
    return [
        alert_id for alert_id in alert_ids if alert_id not in excluded
    ][:CASE_ALERT_OPTION_LIMIT]


def load_cases(path=CASES_FILE):
    """Return all cases. Empty table if none exist yet."""
    if not Path(path).exists():
        return pd.DataFrame(columns=CASE_COLUMNS)
    return pd.read_csv(path, dtype=str).fillna("")


def _save_cases(cases, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cases.to_csv(path, index=False)


def _check_alert_ids(alert_ids, alerts):
    """Stop with a clear message if any alert ID does not exist."""
    known = set(alerts["alert_id"])
    unknown = [a for a in alert_ids if a not in known]
    if unknown:
        raise ValueError("Unknown alert ID(s): " + ", ".join(unknown))


def create_case(title, owner, alert_ids, alerts, path=CASES_FILE):
    """Create a case with a title, an owner and one or more alerts. Returns the new case ID."""
    title = title.strip()
    owner = owner.strip()
    if not title:
        raise ValueError("A case needs a title.")
    if not owner:
        raise ValueError("A case needs an owner.")
    if not alert_ids:
        raise ValueError("Choose at least one alert for the case.")
    _check_alert_ids(alert_ids, alerts)

    cases = load_cases(path)
    number = len(cases) + 1
    case_id = f"C{number:03d}"
    while case_id in set(cases["case_id"]):
        number += 1
        case_id = f"C{number:03d}"

    new_case = pd.DataFrame([{
        "case_id": case_id,
        "title": title,
        "owner": owner,
        "status": "Open",
        "alert_ids": ";".join(alert_ids),
    }])
    cases = pd.concat([cases, new_case], ignore_index=True)
    _save_cases(cases, path)
    append_case_audit(
        case_id,
        "case_created",
        f"title={title}; owner={owner}; alerts={','.join(alert_ids)}",
        path=Path(path).parent / "audit.csv",
    )
    return case_id


def add_alerts_to_case(case_id, new_alert_ids, alerts, path=CASES_FILE):
    """Add more alerts to an existing case. Duplicates are ignored."""
    cases = load_cases(path)
    if case_id not in set(cases["case_id"]):
        raise ValueError("Unknown case: " + case_id)
    _check_alert_ids(new_alert_ids, alerts)

    index = cases.index[cases["case_id"] == case_id][0]
    current = [a for a in cases.at[index, "alert_ids"].split(";") if a]
    for alert_id in new_alert_ids:
        if alert_id not in current:
            current.append(alert_id)
    cases.at[index, "alert_ids"] = ";".join(current)
    _save_cases(cases, path)
    append_case_audit(
        case_id,
        "case_alerts_added",
        f"alerts={','.join(new_alert_ids)}",
        path=Path(path).parent / "audit.csv",
    )


def set_case_status(case_id, status, path=CASES_FILE):
    """Change the status of a case."""
    if status not in CASE_STATUSES:
        raise ValueError("Unknown status: " + status)
    cases = load_cases(path)
    if case_id not in set(cases["case_id"]):
        raise ValueError("Unknown case: " + case_id)
    cases.loc[cases["case_id"] == case_id, "status"] = status
    _save_cases(cases, path)
    append_case_audit(
        case_id,
        "case_status_changed",
        f"status={status}",
        path=Path(path).parent / "audit.csv",
    )


def update_case(case_id, title, owner, path=CASES_FILE):
    """Change a case title or owner."""
    title = title.strip()
    owner = owner.strip()
    if not title:
        raise ValueError("A case needs a title.")
    if not owner:
        raise ValueError("A case needs an owner.")
    cases = load_cases(path)
    if case_id not in set(cases["case_id"]):
        raise ValueError("Unknown case: " + case_id)
    cases.loc[cases["case_id"] == case_id, "title"] = title
    cases.loc[cases["case_id"] == case_id, "owner"] = owner
    _save_cases(cases, path)
    append_case_audit(
        case_id,
        "case_updated",
        f"title={title}; owner={owner}",
        path=Path(path).parent / "audit.csv",
    )


def case_alerts(case_row, alerts):
    """Return the alerts that belong to one case."""
    ids = [a for a in case_row["alert_ids"].split(";") if a]
    return alerts[alerts["alert_id"].isin(ids)]


def build_timeline(alerts_in_case, reviews):
    """Put the case alerts in time order. Alerts with no usable time go last."""
    merged = add_reviews(alerts_in_case, reviews)
    dated = merged[merged["time"].notna()].sort_values("time")
    undated = merged[merged["time"].isna()]
    return pd.concat([dated, undated], ignore_index=True)


def case_report_text(case_row, alerts, reviews):
    """Write the case report as plain text."""
    in_case = case_alerts(case_row, alerts)
    timeline = build_timeline(in_case, reviews)
    open_count = int(timeline["decision"].isin(["Not reviewed", "Needs Review"]).sum())

    lines = [
        f"CASE REPORT {case_row['case_id']}",
        "=" * 40,
        f"Title:  {case_row['title']}",
        f"Owner:  {case_row['owner']}",
        f"Status: {case_row['status']}",
        "Data:   synthetic only. Alerts are signs to check, not proof of an attack.",
        "",
        f"Alerts in this case: {len(timeline)}",
        f"Still open (not reviewed or needs review): {open_count}",
        "",
        "TIMELINE (oldest first; alerts with no time are listed last)",
        "-" * 40,
    ]
    for _, row in timeline.iterrows():
        when = row["timestamp"] if row["timestamp"] else "NO TIMESTAMP"
        host = row["host"] if row["host"] else "no host name"
        lines.append(f"{when} | {row['alert_id']} | {host} | severity {row['severity_hint']}")
        lines.append(f"    What was seen: {row['description']}")
        lines.append(f"    Decision: {row['decision']}")
        if row["note"]:
            lines.append(f"    Note: {row['note']}")
        if row["problem"]:
            lines.append(f"    Data problem: {row['problem']}")
    return "\n".join(lines) + "\n"


def export_cases_csv(cases, alerts, reviews):
    """Create one CSV row for every alert in every case."""
    rows = []
    for _, case in cases.iterrows():
        timeline = build_timeline(case_alerts(case, alerts), reviews)
        for _, alert in timeline.iterrows():
            rows.append({
                "case_id": case["case_id"],
                "case_title": case["title"],
                "owner": case["owner"],
                "case_status": case["status"],
                "alert_id": alert["alert_id"],
                "timestamp": alert["timestamp"],
                "host": alert["host"],
                "source": alert["source"],
                "severity_hint": alert["severity_hint"],
                "decision": alert["decision"],
                "note": alert["note"],
                "data_problem": alert["problem"],
            })
    if not rows:
        return pd.DataFrame(columns=[
            "case_id", "case_title", "owner", "case_status", "alert_id",
            "timestamp", "host", "source", "severity_hint", "decision",
            "note", "data_problem",
        ])
    from soc_health import sanitize_dataframe_for_csv

    return sanitize_dataframe_for_csv(pd.DataFrame(rows))


def case_report_notice(case_row, alerts):
    """Describe the data correctly in a case report without overstating alerts."""
    sources = set(case_alerts(case_row, alerts)["source"].fillna("").astype(str))
    if sources.intersection({"CIC-DDoS2019", "CIC-IDS2017"}):
        return (
            "Benchmark testing data only; not live production traffic. "
            "An alert is a sign to check, not proof of an attack."
        )
    if sources == {"Synthetic"}:
        return "Synthetic data only. An alert is a sign to check, not proof of an attack."
    return "An alert is a sign to check, not proof of an attack."


def case_report_pdf(case_row, alerts, reviews):
    """Create a one-page-style PDF report for a case."""
    from io import BytesIO

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"CASE REPORT {case_row['case_id']}", styles["Title"]),
        Paragraph(f"Title: {case_row['title']}", styles["Heading2"]),
        Paragraph(f"Owner: {case_row['owner']}", styles["Normal"]),
        Paragraph(f"Status: {case_row['status']}", styles["Normal"]),
        Paragraph(case_report_notice(case_row, alerts), styles["Italic"]),
        Spacer(1, 12),
    ]

    timeline = build_timeline(case_alerts(case_row, alerts), reviews)
    for _, row in timeline.iterrows():
        when = row["timestamp"] or "NO TIMESTAMP"
        host = row["host"] or "no host name"
        story.append(Paragraph(
            f"<b>{when} | {row['alert_id']} | {host} | "
            f"{row['severity_hint']} | {row['decision']}</b>",
            styles["Heading3"],
        ))
        story.append(Paragraph(str(row["description"]), styles["BodyText"]))
        if row["note"]:
            story.append(Paragraph(f"Note: {row['note']}", styles["BodyText"]))
        if row["problem"]:
            story.append(Paragraph(f"Data problem: {row['problem']}", styles["BodyText"]))
        story.append(Spacer(1, 8))

    document.build(story)
    return buffer.getvalue()
