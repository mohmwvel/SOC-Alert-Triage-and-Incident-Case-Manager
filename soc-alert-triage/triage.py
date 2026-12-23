"""Helper functions for the SOC Alert Triage and Incident Case Manager.

All data used with this tool is synthetic.
"""

from pathlib import Path
from datetime import datetime, timezone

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


def _convert_cic_csv(path):
    """Convert raw CIC-IDS2017 CSV chunks into the existing SOC alert schema."""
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
        }))

    if not converted:
        raise ValueError(
            "The feature-based CIC detector generated no supported malicious alerts "
            "for this CSV."
        )
    return pd.concat(converted, ignore_index=True)


# ---------- Alerts ----------

def load_alerts(path=ALERTS_FILE):
    """Read the alert file. Raise ValueError with a clear message if columns are missing."""
    try:
        probe = pd.read_csv(path, dtype=str, nrows=5, low_memory=False)
        probe.columns = [str(column).strip() for column in probe.columns]
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as err:
        raise ValueError(f"The CSV could not be read: {err}") from err

    if "Label" in probe.columns:
        if hasattr(path, "seek"):
            path.seek(0)
        converted = _convert_cic_csv(path)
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
    return pd.DataFrame(rows)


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
        Paragraph(
            "Synthetic data only. An alert is a sign to check, not proof of an attack.",
            styles["Italic"],
        ),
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
