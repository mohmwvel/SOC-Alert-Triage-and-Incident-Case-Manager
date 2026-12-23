"""SOC Alert Triage and Incident Case Manager.

Run with:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path
import time
import pandas as pd
import json

from triage import (
    CASE_STATUSES,
    DECISIONS,
    ESCALATION_STATUSES,
    REQUIRED_COLUMNS,
    add_alerts_to_case,
    add_reviews,
    build_timeline,
    case_alerts,
    case_report_text,
    create_case,
    filter_alerts,
    load_alerts,
    load_cases,
    load_reviews,
    save_review,
    set_case_status,
    update_case,
    export_cases_csv,
    search_alerts,
    add_priority,
    case_report_pdf,
    get_alert_audit,
    load_audit,
    get_case_audit,
    append_case_audit,
    find_related_alerts,
    build_data_quality_report,
    mitre_mapping,
    evaluation_report_pdf,
)

st.set_page_config(page_title="SOC Alert Triage", layout="wide")
st.title("SOC Alert Triage and Incident Case Manager")

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR.parent / "MachineLearningCVE"
CIC_MODEL_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "cic_feature_classifier.joblib"
BEST_CIC_MODEL_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "best_feature_classifier.joblib"
BEST_CIC_THRESHOLDS_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "best_feature_thresholds.json"
ADAPTED_CIC_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "cic_ids2017_alerts.csv"
MANIFEST_CIC_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "import_manifest.json"
REPORT_CIC_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "cic_ids2017_report.json"
RUN_HISTORY_CIC_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "evaluation_runs.json"
MODEL_COMPARISON_CIC_PATH = PROJECT_DIR / "testing-data" / "cic-ids2017" / "model_comparison.json"


def load_all_cic_adapted(progress_bar=None, status_text=None):
    """Load the prepared CIC alert CSV in chunks with progress and ETA."""
    if not ADAPTED_CIC_PATH.exists():
        raise ValueError(
            "The full CIC alert file is missing. Run 'python cic_ids2017.py test --force'."
        )

    expected_rows = sum(
        1 for _ in pd.read_csv(ADAPTED_CIC_PATH, usecols=["alert_id"], chunksize=100_000)
    )
    chunk_count = max(1, expected_rows)
    frames = []
    loaded_rows = 0
    started = time.time()
    for index, chunk in enumerate(pd.read_csv(
        ADAPTED_CIC_PATH, dtype=str, chunksize=100_000, low_memory=False
    ), start=1):
        frames.append(chunk)
        loaded_rows += len(chunk)
        elapsed = time.time() - started
        fraction = min(index / chunk_count, 1.0)
        if progress_bar is not None:
            progress_bar.progress(fraction)
        if status_text is not None:
            remaining = max(0.0, elapsed * (1.0 - fraction) / fraction) if fraction else 0.0
            status_text.text(
                f"Loaded {index}/{chunk_count} chunks "
                f"({loaded_rows:,.0f} alerts). "
                f"Estimated time remaining: {remaining:.1f}s"
            )

    combined = pd.concat(frames, ignore_index=True)
    if combined["alert_id"].duplicated().any():
        raise ValueError("Duplicate alert IDs were generated while scanning all CIC files")
    return combined


@st.cache_data(show_spinner=False)
def load_shortcut_csv(source_name, model_marker):
    """Load one local CIC shortcut using the trained flow-feature model."""
    if source_name == "DDoS":
        path = SOURCE_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    elif source_name == "Port Scan":
        path = SOURCE_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
    elif source_name == "All":
        raise ValueError("Use load_all_cic_adapted() for progress reporting")
    else:
        raise ValueError("Unknown CIC shortcut")
    if not path.exists():
        raise ValueError(f"CIC shortcut file was not found: {path}")
    return load_alerts(path)


def cic_model_marker():
    active_model = (
        BEST_CIC_MODEL_PATH
        if BEST_CIC_MODEL_PATH.exists()
        else CIC_MODEL_PATH
    )
    if not active_model.exists():
        return "missing"
    threshold_marker = (
        f"-{BEST_CIC_THRESHOLDS_PATH.stat().st_mtime_ns}"
        if BEST_CIC_THRESHOLDS_PATH.exists()
        else ""
    )
    return f"{active_model.stat().st_mtime_ns}-{active_model.stat().st_size}{threshold_marker}"


st.sidebar.markdown("### CIC-IDS2017 quick shortcuts")
data_mode = st.sidebar.radio(
    "Data mode",
    ["Benchmark testing", "Production guardrail"],
    help="Production mode accepts only existing SOC alert-schema CSV files and rejects CIC Label-column files.",
)

cic_choice = st.sidebar.selectbox(
    "Choose a dataset",
    ["Synthetic", "CIC DDoS", "CIC Port Scan", "All CIC-IDS2017 files"],
    disabled=data_mode == "Production guardrail",
)
load_shortcut = st.sidebar.button(
    "Load selected dataset",
    type="primary",
    disabled=data_mode == "Production guardrail",
)

if data_mode == "Production guardrail":
    st.sidebar.warning(
        "Production guardrail active: use an existing SOC alert-schema CSV. "
        "CIC benchmark files are not accepted."
    )

st.sidebar.markdown("### CIC testing data")
if MANIFEST_CIC_PATH.exists():
    st.sidebar.success("CIC import ready")
    if REPORT_CIC_PATH.exists():
        st.sidebar.caption("Duplicate imports are prevented")
else:
    st.sidebar.info("CIC testing data not imported")

st.sidebar.download_button(
    "Download SOC CSV template",
    data=(PROJECT_DIR / "data" / "alerts.csv").read_bytes(),
    file_name="soc_alert_template.csv",
    mime="text/csv",
)

with st.sidebar.expander("Reset CIC testing data"):
    delete_archive = st.checkbox("Also delete downloaded archive")
    confirm_reset = st.checkbox("I confirm reset")
    if st.button("Reset CIC data"):
        if not confirm_reset:
            st.warning("Enable confirmation before resetting.")
        else:
            from cic_ids2017 import reset_dataset
            reset_dataset(include_archive=delete_archive)
            st.success("CIC testing data reset.")
            st.rerun()

try:
    uploaded = st.sidebar.file_uploader(
        "Upload alert CSV",
        type=["csv"],
        help="Upload an existing SOC alert CSV or a raw CIC-IDS2017 CSV. Raw CIC labels are converted automatically.",
    )
    upload_error = None
    if "active_source" not in st.session_state:
        st.session_state["active_source"] = "Synthetic"

    if uploaded is not None:
        try:
            probe = pd.read_csv(uploaded, dtype=str, nrows=5, low_memory=False)
            probe.columns = [str(column).strip() for column in probe.columns]
            if "Label" not in probe.columns:
                missing_required = [
                    column for column in REQUIRED_COLUMNS
                    if column not in probe.columns
                ]
                if missing_required:
                    found = ", ".join(str(column) for column in probe.columns)
                    raise ValueError(
                        "Unsupported CSV: "
                        f"found [{found}], but expected SOC alert columns or a CIC-IDS2017 Label column."
                    )
            if data_mode == "Production guardrail" and "Label" in probe.columns:
                raise ValueError(
                    "CIC benchmark CSV rejected in Production guardrail mode."
                )
            if hasattr(uploaded, "seek"):
                uploaded.seek(0)
            alerts = load_alerts(uploaded)
            if "Label" in probe.columns:
                active_source = "CIC-IDS2017 uploaded file"
            else:
                active_source = "Synthetic"
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as err:
            upload_error = str(err)
            alerts = load_alerts()
            active_source = "Synthetic"
            st.session_state["active_source"] = "Synthetic"
    elif load_shortcut:
        if data_mode == "Production guardrail":
            raise ValueError(
                "CIC shortcuts are disabled in Production guardrail mode."
            )
        if cic_choice == "Synthetic":
            alerts = load_alerts()
            active_source = "Synthetic"
        else:
            shortcut_name = {
                "CIC DDoS": "DDoS",
                "CIC Port Scan": "Port Scan",
                "All CIC-IDS2017 files": "All",
            }[cic_choice]
            if shortcut_name == "All":
                progress = st.progress(0)
                status = st.empty()
                alerts = load_all_cic_adapted(progress, status)
                progress.progress(1.0)
                status.success(f"All {len(alerts):,} CIC test alerts loaded.")
            else:
                with st.spinner("Scanning CIC-IDS2017 file with the feature model..."):
                    alerts = load_shortcut_csv(shortcut_name, cic_model_marker())
            active_source = cic_choice
        st.session_state["active_source"] = active_source
    else:
        active_source = st.session_state["active_source"]
        if active_source == "CIC DDoS":
            alerts = load_shortcut_csv("DDoS", cic_model_marker())
        elif active_source == "CIC Port Scan":
            alerts = load_shortcut_csv("Port Scan", cic_model_marker())
        elif active_source == "All CIC-IDS2017 files":
            progress = st.progress(0)
            status = st.empty()
            alerts = load_all_cic_adapted(progress, status)
        else:
            alerts = load_alerts()
except ValueError as err:
    upload_error = str(err)
    alerts = load_alerts()
    active_source = "Synthetic"
    st.session_state["active_source"] = "Synthetic"

if upload_error:
    st.sidebar.caption(
        "Unsupported CSV. Use SOC alert columns or a CIC-IDS2017 file with a Label column."
    )

if data_mode == "Production guardrail":
    st.caption(
        "Production guardrail active. Upload only an existing SOC alert-schema CSV."
    )
elif active_source == "Synthetic":
    st.caption("Synthetic data only. An alert is a sign to check, not proof of an attack.")
else:
    st.caption(
        f"CIC-IDS2017 testing data: {active_source}. "
        "This is benchmark data, not live production traffic."
    )

if "destination_port" not in alerts.columns:
    alerts["destination_port"] = ""
if "cic_original_label" not in alerts.columns:
    alerts["cic_original_label"] = ""
if "feature_explanation" not in alerts.columns:
    alerts["feature_explanation"] = ""
if "mitre_technique_id" not in alerts.columns:
    alerts["mitre_technique_id"] = "N/A"
if "mitre_technique_name" not in alerts.columns:
    alerts["mitre_technique_name"] = "Unmapped"
if active_source != "Synthetic" and "source" in alerts.columns:
    cic_mask = alerts["source"].eq("CIC-IDS2017")
    mapped = alerts.loc[cic_mask, "event_type"].map(mitre_mapping)
    alerts.loc[cic_mask, "mitre_technique_id"] = mapped.map(lambda item: item[0])
    alerts.loc[cic_mask, "mitre_technique_name"] = mapped.map(lambda item: item[1])
if active_source != "Synthetic" and "source" in alerts.columns:
    cic_mask = alerts["source"].eq("CIC-IDS2017")
    alerts.loc[cic_mask, "source_ip"] = "N/A"
    alerts.loc[cic_mask, "username"] = "N/A"
    if "destination_port" in alerts.columns:
        alerts.loc[cic_mask, "host"] = alerts.loc[cic_mask, "destination_port"].map(
            lambda port: f"Port {port}" if str(port).strip() else "Unknown port"
        )
    alerts.loc[cic_mask, "description"] = alerts.loc[cic_mask].apply(
        lambda row: (
            f"Feature-model prediction: {row['event_type']}; "
            f"CIC ground truth: {row.get('cic_original_label', 'Unknown')}; "
            f"destination port={row.get('destination_port', 'Unknown')}"
        ),
        axis=1,
    )
if "event_type" in alerts.columns and "severity_hint" in alerts.columns:
    alerts.loc[
        alerts["source"].eq("CIC-IDS2017"),
        "severity_hint",
    ] = alerts.loc[
        alerts["source"].eq("CIC-IDS2017"),
        "event_type",
    ].map({
        "DDoS": "high",
        "DoS": "high",
        "Brute Force": "medium",
        "Port Scan": "medium",
        "Bot": "medium",
        "Web Attack": "high",
        "Infiltration": "high",
        "Heartbleed": "high",
    }).fillna("low")
if "problem" not in alerts.columns:
    alerts["problem"] = ""
if "time" not in alerts.columns:
    alerts["time"] = pd.to_datetime(
        alerts["timestamp"].replace("", None),
        errors="coerce",
    )
if "timestamp" in alerts.columns:
    alerts["timestamp"] = alerts["timestamp"].replace(
        ["", "nan", "NaN", "None", "N/A"],
        "",
    )

reviews = load_reviews()
all_alerts = add_reviews(alerts, reviews)
all_alerts = add_priority(all_alerts)
cases = load_cases()

tab_dashboard, tab_list, tab_review, tab_cases, tab_datasets = st.tabs(
    ["1. Dashboard", "2. Alert list", "3. Review an alert", "4. Incident cases", "5. Dataset Manager"]
)

# ---------- Tab 1: dashboard ----------
with tab_dashboard:
    st.write("A quick summary of the work queue.")

    counts = all_alerts["decision"].value_counts().reindex(DECISIONS, fill_value=0)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total alerts", len(all_alerts))
    d2.metric("Not reviewed", int(counts["Not reviewed"]))
    d3.metric("Needs review", int(counts["Needs Review"]))
    d4.metric("Open cases", int((cases["status"] != "Closed").sum()) if not cases.empty else 0)

    quality = build_data_quality_report(all_alerts)
    with st.expander("Data-quality summary"):
        q1, q2, q3 = st.columns(3)
        q1.metric("Missing required values", sum(quality["missing_required_values"].values()))
        q2.metric("Duplicate alert IDs", quality["duplicate_alert_ids"])
        q3.metric("Invalid timestamps", quality["invalid_timestamp"])
        st.write("Missing values by column:")
        st.dataframe(
            pd.DataFrame(
                list(quality["missing_required_values"].items()),
                columns=["column", "missing_count"],
            ),
            hide_index=True,
            width="stretch",
        )

    if RUN_HISTORY_CIC_PATH.exists():
        run_history = json.loads(RUN_HISTORY_CIC_PATH.read_text(encoding="utf-8"))
        if run_history:
            st.markdown("**CIC evaluation run history**")
            history_rows = []
            for run in run_history:
                metrics = run["binary_soc_metrics"]
                history_rows.append({
                    "timestamp": run["run_timestamp"],
                    "records": run["total_records"],
                    "precision": round(metrics["precision"], 6),
                    "recall": round(metrics["recall"], 6),
                    "f1": round(metrics["f1"], 6),
                    "fpr": round(metrics["false_positive_rate"], 6),
                })
            st.dataframe(history_rows, hide_index=True, width="stretch")

    if MODEL_COMPARISON_CIC_PATH.exists():
        model_report = json.loads(MODEL_COMPARISON_CIC_PATH.read_text(encoding="utf-8"))
        with st.expander("Model comparison and confusion matrix"):
            comparison_rows = model_report.get("model_comparison", [])
            if comparison_rows:
                comparison_df = pd.DataFrame(comparison_rows)
                st.markdown("**Cross-day test recall and F1**")
                st.bar_chart(
                    comparison_df.set_index("model")[["test_recall", "test_f1"]]
                )
                st.dataframe(
                    comparison_df[
                        ["model", "test_precision", "test_recall", "test_f1",
                         "test_fpr", "test_true_positives", "test_false_positives",
                         "test_false_negatives", "test_true_negatives"]
                    ],
                    hide_index=True,
                    width="stretch",
                )
            labels = model_report.get("selected_multiclass_labels", [])
            matrix = model_report.get("selected_multiclass_confusion_matrix", [])
            if labels and matrix:
                st.markdown("**Selected-model multiclass confusion matrix**")
                st.caption("Rows are actual classes; columns are predicted classes.")
                st.dataframe(
                    pd.DataFrame(matrix, index=labels, columns=labels),
                    width="stretch",
                )

    if REPORT_CIC_PATH.exists():
        strict_report = json.loads(REPORT_CIC_PATH.read_text(encoding="utf-8"))
        st.download_button(
            "Download CIC evaluation report (PDF)",
            data=evaluation_report_pdf(strict_report),
            file_name="cic_ids2017_evaluation_report.pdf",
            mime="application/pdf",
        )

    chart_col, alert_col = st.columns(2)
    with chart_col:
        st.markdown("**Alerts by predicted attack category**")
        category_counts = all_alerts["event_type"].value_counts()
        st.bar_chart(category_counts)
    with alert_col:
        st.markdown("**Highest-priority alerts**")
        st.dataframe(
            all_alerts.sort_values("priority_score", ascending=False)[
                ["priority_score", "priority", "alert_id", "event_type",
                 "host", "destination_port", "severity_hint", "description",
                 "cic_original_label", "decision", "problem"]
            ].head(10),
            hide_index=True,
            width="stretch",
        )

# ---------- Tab 1: alert list ----------
with tab_list:
    st.write("Filter the alerts by host or by severity.")

    col_a, col_b, col_c = st.columns(3)
    is_cic_view = active_source != "Synthetic"
    if is_cic_view and "destination_port" in alerts.columns:
        host_choice = col_a.selectbox(
            "Destination port",
            ["All"] + sorted(
                str(port) for port in alerts["destination_port"].dropna().unique()
                if str(port).strip()
            )[:500],
        )
    else:
        host_choice = col_a.selectbox(
            "Host", ["All"] + sorted(h for h in alerts["host"].unique() if h)
        )
    sev_choice = col_b.selectbox("Severity", ["All", "low", "medium", "high"])
    search_text = col_c.text_input("Search", placeholder="Try: VPN or user_mona")

    if is_cic_view and "destination_port" in all_alerts.columns:
        shown = all_alerts if host_choice == "All" else all_alerts[
            all_alerts["destination_port"].astype(str) == host_choice
        ]
        shown = filter_alerts(shown, "All", sev_choice)
    else:
        shown = filter_alerts(all_alerts, host_choice, sev_choice)
    shown = search_alerts(shown, search_text)
    priority_choice = st.radio(
        "Priority",
        ["All", "High", "Medium", "Low"],
        horizontal=True,
    )
    if priority_choice != "All":
        shown = shown[shown["priority"] == priority_choice]
    shown = shown.sort_values(["priority_score", "alert_id"], ascending=[False, True])
    shown = shown.head(500)

    m1, m2, m3 = st.columns(3)
    m1.metric("Alerts in file", len(alerts))
    m2.metric("Alerts shown", len(shown))
    m3.metric("Alerts with a data problem", int((alerts["problem"] != "").sum()))
    st.caption("For fast display, the alert table shows at most 500 matching rows.")

    if is_cic_view:
        st.dataframe(
            shown[
                ["alert_id", "destination_port", "event_type", "severity_hint",
                 "priority_score", "priority", "description", "cic_original_label",
                 "problem", "decision"]
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.dataframe(
            shown[
                ["alert_id", "timestamp", "host", "username", "source_ip",
                 "event_type", "severity_hint", "priority_score", "priority",
                 "description", "problem", "decision"]
            ],
            hide_index=True,
            width="stretch",
        )

# ---------- Tab 2: review ----------
with tab_review:
    st.write("Pick an alert, read the details, then record your decision.")

    REVIEW_PAGE_SIZE = 1000
    review_page_count = max(1, (len(alerts) + REVIEW_PAGE_SIZE - 1) // REVIEW_PAGE_SIZE)
    review_page = st.number_input(
        "Alert page",
        min_value=1,
        max_value=review_page_count,
        value=1,
        step=1,
        help="Large CIC datasets are split into pages for a faster interface.",
    )
    page_start = (int(review_page) - 1) * REVIEW_PAGE_SIZE
    page_alert_ids = alerts["alert_id"].tolist()[page_start:page_start + REVIEW_PAGE_SIZE]
    chosen = st.selectbox("Alert", page_alert_ids, key="review_pick")
    row = all_alerts[all_alerts["alert_id"] == chosen].iloc[0]

    left, right = st.columns([1, 1])
    with left:
        st.subheader(f"Alert {chosen}")
        st.write(f"**Time:** {row['timestamp'] or 'missing'}")
        if active_source != "Synthetic":
            st.write(f"**Destination port:** {row.get('destination_port', 'N/A')}")
            st.write("**Source IP:** N/A (CIC ML CSV has no IP fields)")
            st.write("**User:** N/A")
        else:
            st.write(f"**Host:** {row['host'] or 'missing'}")
            st.write(f"**User:** {row['username']}")
            st.write(f"**Source IP:** {row['source_ip']}")
        st.write(f"**Tool:** {row['source']}  |  **Type:** {row['event_type']}")
        st.write(f"**Severity hint from the tool:** {row['severity_hint']}")
        st.write(
            f"**MITRE ATT&CK:** {row.get('mitre_technique_id', 'N/A')} "
            f"- {row.get('mitre_technique_name', 'Unmapped')}"
        )
        st.write(f"**What was seen:** {row['description']}")
        if row.get("feature_explanation"):
            st.info("**Feature explanation:** " + str(row["feature_explanation"]))
        if row["problem"]:
            st.warning("Data problem: " + row["problem"])

    with right:
        current = row["decision"]
        default_index = DECISIONS.index(current) if current in DECISIONS else 0
        decision = st.radio("Your decision", DECISIONS, index=default_index)
        escalation_current = row.get("escalation_status", "Not escalated")
        escalation_index = ESCALATION_STATUSES.index(escalation_current) if escalation_current in ESCALATION_STATUSES else 0
        escalation_status = st.selectbox(
            "Escalation status",
            ESCALATION_STATUSES,
            index=escalation_index,
        )
        note = st.text_area("Notes", value=row["note"], height=150)

        if st.button("Save review"):
            save_review(chosen, decision, note, escalation_status)
            st.success(f"Saved: {chosen} is marked '{decision}'. It will stay after a restart.")
            st.rerun()

        st.write(f"**Saved decision:** {row['decision']}")
        st.write(f"**Escalation:** {row.get('escalation_status', 'Not escalated')}")
        alert_audit = get_alert_audit(chosen)
        if not alert_audit.empty:
            st.markdown("**Audit trail**")
            st.dataframe(
                alert_audit[
                    ["timestamp", "decision", "escalation_status", "note"]
                ],
                hide_index=True,
                width="stretch",
            )
        related = find_related_alerts(row, all_alerts, limit=10)
        if not related.empty:
            st.markdown("**Related alerts**")
            st.dataframe(
                related[
                    ["alert_id", "event_type", "host", "destination_port",
                     "severity_hint", "decision"]
                ],
                hide_index=True,
                width="stretch",
            )
        full_audit = load_audit()
        if not full_audit.empty:
            st.download_button(
                "Download full analyst audit CSV",
                data=full_audit.to_csv(index=False),
                file_name="soc_analyst_audit.csv",
                mime="text/csv",
            )

# ---------- Tab 3: incident cases ----------
with tab_cases:
    st.write("Group related alerts into a case. Then follow the timeline and export a report.")

    st.subheader("Create a case")
    with st.form("new_case", clear_on_submit=True):
        title = st.text_input("Case title", placeholder="e.g. Suspicious VPN logins for one user")
        owner = st.text_input("Case owner", placeholder="e.g. Analyst name")
        case_alert_options = alerts["alert_id"].tolist()[:500]
        picked = st.multiselect(
            "Alerts to include (first 500 for fast selection)",
            case_alert_options,
        )
        submitted = st.form_submit_button("Create case")

    if submitted:
        try:
            new_id = create_case(title, owner, picked, alerts)
            st.success(f"Case {new_id} created with {len(picked)} alert(s).")
            st.rerun()
        except ValueError as err:
            st.error(str(err))

    if cases.empty:
        st.info("No cases yet. Create one above.")
    else:
        st.subheader("Open a case")
        case_ids = cases["case_id"].tolist()
        case_pick = st.selectbox(
            "Case",
            case_ids,
            format_func=lambda cid: f"{cid}: {cases.set_index('case_id').at[cid, 'title']}",
        )
        case_row = cases[cases["case_id"] == case_pick].iloc[0]

        info_col, status_col = st.columns([3, 1])
        with info_col:
            st.write(f"**Title:** {case_row['title']}")
            st.write(f"**Owner:** {case_row['owner']}")
            st.write(f"**Alerts:** {case_row['alert_ids'].replace(';', ', ')}")
        with status_col:
            new_status = st.selectbox(
                "Status",
                CASE_STATUSES,
                index=CASE_STATUSES.index(case_row["status"]),
                key="status_pick",
            )
            if st.button("Update status"):
                set_case_status(case_pick, new_status)
                st.rerun()

        with st.expander("Edit case title or owner"):
            edit_title = st.text_input("Case title", value=case_row["title"], key="edit_title")
            edit_owner = st.text_input("Case owner", value=case_row["owner"], key="edit_owner")
            if st.button("Save case details"):
                try:
                    update_case(case_pick, edit_title, edit_owner)
                    st.success("Case details updated.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

        st.markdown("**Timeline (oldest first)**")
        timeline = build_timeline(case_alerts(case_row, alerts), reviews)
        st.dataframe(
            timeline[["timestamp", "alert_id", "host", "event_type",
                      "description", "decision", "note", "problem"]],
            hide_index=True,
            width="stretch",
        )
        case_audit = get_case_audit(case_pick)
        if not case_audit.empty:
            st.markdown("**Case audit history**")
            st.dataframe(
                case_audit[
                    ["timestamp", "action", "decision", "note"]
                ],
                hide_index=True,
                width="stretch",
            )

        st.markdown("**Add more alerts to this case**")
        already = set(case_row["alert_ids"].split(";"))
        extra_options = [a for a in alerts["alert_id"].tolist() if a not in already]
        extra = st.multiselect("Alerts to add", extra_options, key="extra_pick")
        if st.button("Add alerts"):
            if extra:
                add_alerts_to_case(case_pick, extra, alerts)
                st.rerun()

        report = case_report_text(case_row, alerts, reviews)
        st.download_button(
            "Download case report (.txt)",
            data=report,
            file_name=f"{case_pick}_case_report.txt",
            mime="text/plain",
        )
        st.download_button(
            "Download case report (.pdf)",
            data=case_report_pdf(case_row, alerts, reviews),
            file_name=f"{case_pick}_case_report.pdf",
            mime="application/pdf",
        )
        with st.expander("Preview the report"):
            st.code(report, language=None)

    if not cases.empty:
        st.divider()
        st.subheader("Export all cases")
        export_df = export_cases_csv(cases, alerts, reviews)
        st.download_button(
            "Download all cases as CSV",
            data=export_df.to_csv(index=False),
            file_name="all_soc_cases.csv",
            mime="text/csv",
        )

with tab_datasets:
    try:
        from dataset_manager.dashboard import render_dataset_manager
        render_dataset_manager()
    except Exception as err:
        st.error("Dataset Manager could not be displayed: " + str(err))

st.divider()
counts = all_alerts["decision"].value_counts().reindex(DECISIONS, fill_value=0)
st.write("**Review progress:** " + "  |  ".join(f"{k}: {v}" for k, v in counts.items()))
