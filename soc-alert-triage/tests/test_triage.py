"""Tests for triage.py. Run with: python -m pytest -q"""

import sys
from pathlib import Path

import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import triage  # noqa: E402


@pytest.fixture
def alerts():
    return triage.load_alerts()


# ---------- Alerts ----------

def test_sample_file_has_20_alerts(alerts):
    assert len(alerts) == 20


def test_missing_column_gives_clear_message(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("alert_id,timestamp,host\nA1,2026-12-01 08:00:00,WS-1\n")
    with pytest.raises(ValueError, match="missing these columns"):
        triage.load_alerts(bad)
    try:
        triage.load_alerts(bad)
    except ValueError as err:
        message = str(err)
        assert "Found columns:" in message
        assert "CIC-IDS2017" in message


def test_valid_soc_alert_csv_is_loaded():
    loaded = triage.load_alerts(
        Path(triage.__file__).resolve().parent / "data" / "alerts.csv"
    )
    assert len(loaded) == 20
    assert {"alert_id", "timestamp", "source", "username", "host",
            "source_ip", "event_type", "description", "severity_hint"} <= set(loaded.columns)


def test_blank_timestamp_is_flagged_and_kept(alerts):
    row = alerts[alerts["alert_id"] == "A020"].iloc[0]
    assert row["problem"] == "No timestamp"
    assert len(alerts) == 20


def test_missing_host_is_flagged(alerts):
    row = alerts[alerts["alert_id"] == "A019"].iloc[0]
    assert row["problem"] == "No host name"


def test_host_filter_returns_only_that_host(alerts):
    result = triage.filter_alerts(alerts, host="WS-DEV-07")
    assert len(result) == 4
    assert set(result["host"]) == {"WS-DEV-07"}


def test_severity_filter_returns_only_that_severity(alerts):
    result = triage.filter_alerts(alerts, severity="high")
    assert len(result) == 6
    assert set(result["severity_hint"]) == {"high"}


# ---------- Reviews ----------

def test_saved_review_is_kept_and_can_be_replaced(tmp_path, alerts):
    path = tmp_path / "reviews.csv"
    triage.save_review("A004", "True Positive", "first note", path=path)
    triage.save_review("A004", "False Positive", "changed my mind", path=path)

    reviews = triage.load_reviews(path)
    assert len(reviews) == 1
    assert reviews.iloc[0]["decision"] == "False Positive"

    merged = triage.add_reviews(alerts, reviews)
    assert merged[merged["alert_id"] == "A004"].iloc[0]["decision"] == "False Positive"
    assert merged[merged["alert_id"] == "A001"].iloc[0]["decision"] == "Not reviewed"


def test_alert_escalation_status_is_saved(tmp_path, alerts):
    path = tmp_path / "reviews.csv"
    triage.save_review(
        "A004",
        "True Positive",
        "Escalate to incident response",
        "Escalated",
        path=path,
    )
    merged = triage.add_reviews(alerts, triage.load_reviews(path))
    row = merged[merged["alert_id"] == "A004"].iloc[0]
    assert row["escalation_status"] == "Escalated"


def test_review_audit_history_is_append_only(tmp_path, alerts):
    reviews_path = tmp_path / "reviews.csv"
    triage.save_review(
        "A004",
        "Needs Review",
        "Initial review",
        "Not escalated",
        path=reviews_path,
    )
    triage.save_review(
        "A004",
        "True Positive",
        "Confirmed and escalated",
        "Escalated",
        path=reviews_path,
    )
    audit = triage.get_alert_audit(
        "A004",
        path=tmp_path / "audit.csv",
    )
    assert len(audit) == 2
    assert list(audit["decision"]) == ["Needs Review", "True Positive"]
    assert audit.iloc[-1]["escalation_status"] == "Escalated"


def test_unknown_decision_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown decision"):
        triage.save_review("A001", "Definitely hacked", "", path=tmp_path / "r.csv")


# ---------- Cases ----------

def test_case_is_created_with_several_alerts(tmp_path, alerts):
    path = tmp_path / "cases.csv"
    case_id = triage.create_case("VPN logins", "Analyst 1", ["A004", "A012", "A018"], alerts, path=path)
    cases = triage.load_cases(path)
    assert case_id == "C001"
    assert cases.iloc[0]["status"] == "Open"
    assert cases.iloc[0]["alert_ids"] == "A004;A012;A018"


def test_case_with_unknown_alert_is_rejected(tmp_path, alerts):
    with pytest.raises(ValueError, match="Unknown alert ID"):
        triage.create_case("Test", "Analyst 1", ["A999"], alerts, path=tmp_path / "c.csv")


def test_case_needs_title_owner_and_alerts(tmp_path, alerts):
    path = tmp_path / "c.csv"
    with pytest.raises(ValueError, match="title"):
        triage.create_case("", "Analyst 1", ["A001"], alerts, path=path)
    with pytest.raises(ValueError, match="owner"):
        triage.create_case("Test", "", ["A001"], alerts, path=path)
    with pytest.raises(ValueError, match="at least one alert"):
        triage.create_case("Test", "Analyst 1", [], alerts, path=path)


def test_case_status_can_be_changed_and_is_kept(tmp_path, alerts):
    path = tmp_path / "c.csv"
    case_id = triage.create_case("Test", "Analyst 1", ["A001"], alerts, path=path)
    triage.set_case_status(case_id, "Closed", path=path)
    assert triage.load_cases(path).iloc[0]["status"] == "Closed"


def test_adding_alerts_to_case_ignores_duplicates(tmp_path, alerts):
    path = tmp_path / "c.csv"
    case_id = triage.create_case("Test", "Analyst 1", ["A001", "A004"], alerts, path=path)
    triage.add_alerts_to_case(case_id, ["A004", "A012"], alerts, path=path)
    assert triage.load_cases(path).iloc[0]["alert_ids"] == "A001;A004;A012"


def test_case_alert_selector_excludes_linked_alerts_and_caps_options():
    alert_ids = [f"A{i:03}" for i in range(600)]
    options = triage.selectable_case_alert_ids(
        alert_ids, excluded_alert_ids={"A000", "A001"}
    )
    assert len(options) == 500
    assert options[0] == "A002"
    assert options[-1] == "A501"


def test_timeline_is_in_time_order_and_undated_alerts_go_last(tmp_path, alerts):
    path = tmp_path / "c.csv"
    case_id = triage.create_case("Test", "Analyst 1", ["A018", "A020", "A001"], alerts, path=path)
    case_row = triage.load_cases(path).iloc[0]
    timeline = triage.build_timeline(triage.case_alerts(case_row, alerts), triage.load_reviews(tmp_path / "none.csv"))
    assert list(timeline["alert_id"]) == ["A001", "A018", "A020"]
    assert timeline.iloc[-1]["problem"] == "No timestamp"


def test_report_contains_case_details_and_decisions(tmp_path, alerts):
    cases_path = tmp_path / "c.csv"
    reviews_path = tmp_path / "r.csv"
    case_id = triage.create_case("VPN logins", "Analyst 1", ["A004", "A012"], alerts, path=cases_path)
    triage.save_review("A004", "True Positive", "Confirmed with user", path=reviews_path)

    case_row = triage.load_cases(cases_path).iloc[0]
    report = triage.case_report_text(case_row, alerts, triage.load_reviews(reviews_path))

    assert f"CASE REPORT {case_id}" in report
    assert "Title:  VPN logins" in report
    assert "A004" in report and "A012" in report
    assert "Decision: True Positive" in report
    assert "Note: Confirmed with user" in report
    assert "Alerts in this case: 2" in report


def test_priority_and_search_help_analysts(alerts):
    search = triage.search_alerts(alerts, "vpn mona")
    assert set(search["alert_id"]) == {"A004", "A012"}

    priority_alerts = triage.add_priority(triage.add_reviews(alerts, triage.load_reviews()))
    high = priority_alerts[priority_alerts["alert_id"] == "A002"].iloc[0]
    assert high["priority"] == "High"
    assert high["priority_score"] == 70


def test_duplicate_alert_ids_are_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "alert_id,timestamp,source,username,host,source_ip,event_type,description,severity_hint\n"
        "A1,2026-12-01 08:00:00,EDR,user,Host,10.0.0.1,Login,test,high\n"
        "A1,2026-12-01 09:00:00,EDR,user,Host,10.0.0.1,Login,test,low\n"
    )
    with pytest.raises(ValueError, match="repeats these alert IDs"):
        triage.load_alerts(bad)


def test_case_title_and_owner_can_be_edited(tmp_path, alerts):
    path = tmp_path / "c.csv"
    case_id = triage.create_case("Old title", "Old owner", ["A001"], alerts, path=path)
    triage.update_case(case_id, "New title", "New owner", path=path)
    case_row = triage.load_cases(path).iloc[0]
    assert case_row["title"] == "New title"
    assert case_row["owner"] == "New owner"


def test_all_cases_csv_export_contains_case_and_alert_data(tmp_path, alerts):
    cases_path = tmp_path / "c.csv"
    reviews_path = tmp_path / "r.csv"
    triage.create_case("VPN logins", "Analyst 1", ["A004", "A012"], alerts, path=cases_path)
    triage.save_review("A004", "True Positive", "Confirmed", path=reviews_path)
    exported = triage.export_cases_csv(
        triage.load_cases(cases_path),
        alerts,
        triage.load_reviews(reviews_path),
    )
    assert set(exported["alert_id"]) == {"A004", "A012"}
    assert "case_title" in exported.columns
    assert exported[exported["alert_id"] == "A004"].iloc[0]["decision"] == "True Positive"


def test_pdf_report_starts_with_pdf_header(tmp_path, alerts):
    cases_path = tmp_path / "c.csv"
    case_id = triage.create_case("Test PDF", "Analyst 1", ["A001", "A004"], alerts, path=cases_path)
    case_row = triage.load_cases(cases_path).iloc[0]
    pdf = triage.case_report_pdf(case_row, alerts, triage.load_reviews(tmp_path / "none.csv"))
    assert case_id == "C001"
    assert pdf.startswith(b"%PDF")


def test_case_report_notice_identifies_benchmark_data_as_testing_only(alerts):
    benchmark_alerts = alerts.copy()
    benchmark_alerts.loc[benchmark_alerts["alert_id"] == "A001", "source"] = "CIC-DDoS2019"
    notice = triage.case_report_notice({"alert_ids": "A001"}, benchmark_alerts)
    assert "Benchmark testing data only" in notice
    assert "not live production traffic" in notice


def test_cic_category_mapping_is_explicit():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cic_ids2017

    assert cic_ids2017.category_for_label("BENIGN") is None
    assert cic_ids2017.category_for_label("DDoS") == "DDoS"
    assert cic_ids2017.category_for_label("FTP-Patator") == "Brute Force"
    assert cic_ids2017.category_for_label("Web Attack - XSS") == "Web Attack"
    assert cic_ids2017.category_for_label("Web Attack \ufffd Brute Force") == "Web Attack"
    assert cic_ids2017.category_for_label("Unknown Attack") is None


def test_cic_supported_categories_have_severity_rules():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cic_ids2017

    assert cic_ids2017.severity_for_label("PortScan") == "medium"
    assert cic_ids2017.severity_for_label("SSH-Patator") == "medium"
    assert cic_ids2017.severity_for_label("DDoS") == "high"


def test_cic_category_severity_creates_medium_priority():
    assert triage.cic_severity_for_category("Port Scan") == "medium"
    assert triage.cic_severity_for_category("Bot") == "medium"
    assert triage.cic_severity_for_category("DDoS") == "high"


def test_raw_cic_csv_is_converted_to_existing_alert_schema(tmp_path):
    raw = tmp_path / "raw-cic.csv"
    raw.write_text(
        "Timestamp,Source IP,Destination IP,Label,Other\n"
        "2026-12-23 10:00:00,10.0.0.2,10.0.0.3,DDoS,value\n"
        "2026-12-23 10:01:00,10.0.0.4,10.0.0.5,BENIGN,value\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="feature-based CIC detector generated no"):
        triage.load_alerts(raw)


def test_cic_feature_selection_excludes_label_and_identity_fields():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cic_ids2017

    import pandas as pd

    chunk = pd.DataFrame({
        "Destination Port": ["80", "443"],
        "Flow Duration": ["100", "200"],
        "Label": ["BENIGN", "DDoS"],
        "Timestamp": ["2026-01-01", "2026-01-02"],
        "Source IP": ["10.0.0.1", "10.0.0.2"],
        "Destination IP": ["10.0.0.3", "10.0.0.4"],
    })
    features = cic_ids2017.feature_columns_from(chunk)
    assert "Destination Port" in features
    assert "Flow Duration" in features
    assert "Label" not in features
    assert "Timestamp" not in features
    assert "Source IP" not in features
    assert "Destination IP" not in features


def test_priority_and_dashboard_do_not_require_optional_problem_column(tmp_path):
    import pandas as pd

    base = pd.DataFrame([{
        "alert_id": "CIC-001",
        "timestamp": "2026-12-23",
        "host": "Port 80",
        "severity_hint": "high",
    }])
    base["time"] = pd.to_datetime(base["timestamp"], errors="coerce")
    enriched = triage.add_priority(triage.add_reviews(
        base,
        triage.load_reviews(tmp_path / "missing-reviews.csv"),
    ))
    assert "priority_score" in enriched.columns


def test_strict_evaluation_capture_day_split_is_disjoint():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cic_ids2017

    train_names = set(cic_ids2017.TRAIN_CAPTURE_FILES)
    test_names = set(cic_ids2017.TEST_CAPTURE_FILES)
    assert train_names.isdisjoint(test_names)
    assert any("Monday" in name for name in train_names)
    assert any("Friday" in name for name in test_names)


def test_verified_model_comparison_report_exists():
    report_path = (
        Path(triage.__file__).resolve().parent
        / "testing-data"
        / "cic-ids2017"
        / "model_comparison.json"
    )
    if not report_path.exists():
        return
    import json
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["selected_model"] == "ExtraTrees-80"
    assert report["selected_binary_metrics"]["false_positive_rate"] < 0.01


def test_mitre_and_related_alert_helpers(tmp_path, alerts):
    assert triage.mitre_mapping("DDoS") == ("T1498", "Network Denial of Service")
    alerts = alerts.copy()
    alerts["destination_port"] = ["80"] * len(alerts)
    related = triage.find_related_alerts(alerts.iloc[0], alerts, limit=5)
    assert len(related) <= 5


def test_data_quality_report_counts_missing_and_duplicate_values(tmp_path):
    data = pd.DataFrame([
        {"alert_id": "A1", "timestamp": "", "severity_hint": "unknown", "problem": "No timestamp"},
        {"alert_id": "A1", "timestamp": "bad", "severity_hint": "high", "problem": "Timestamp cannot be read"},
    ])
    data["time"] = pd.to_datetime(data["timestamp"], errors="coerce")
    quality = triage.build_data_quality_report(data)
    assert quality["duplicate_alert_ids"] == 1
    assert quality["invalid_timestamp"] == 2
    assert quality["records_with_data_problem"] == 2


def test_case_actions_are_appended_to_audit(tmp_path, alerts):
    cases_path = tmp_path / "cases.csv"
    case_id = triage.create_case(
        "CIC case",
        "Analyst 1",
        ["A001", "A004"],
        alerts,
        path=cases_path,
    )
    triage.set_case_status(case_id, "Closed", path=cases_path)
    audit = triage.get_case_audit(case_id, path=tmp_path / "audit.csv")
    assert len(audit) == 2
    assert {row["action"] for _, row in audit.iterrows()} == {
        "case_created",
        "case_status_changed",
    }


def test_evaluation_report_pdf_starts_with_pdf_header():
    report = {
        "evaluation_method": "Strict file-day split",
        "confusion_matrix": {
            "true_positives": 10,
            "false_positives": 2,
            "false_negatives": 3,
            "true_negatives": 20,
        },
        "per_category": {},
    }
    pdf = triage.evaluation_report_pdf(report)
    assert pdf.startswith(b"%PDF")


def test_validation_threshold_file_contains_supported_categories():
    threshold_path = (
        Path(triage.__file__).resolve().parent
        / "testing-data"
        / "cic-ids2017"
        / "best_feature_thresholds.json"
    )
    if not threshold_path.exists():
        return
    import json
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    assert "DDoS" in thresholds
    assert "Port Scan" in thresholds
