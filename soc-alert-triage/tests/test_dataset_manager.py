"""Focused Dataset Manager workflow tests."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_manager.catalog import initialize_store, connect, rows
from dataset_manager.discover import discover_local_cic
from dataset_manager.validate import validate_dataset
from dataset_manager.features import map_dataset_features
from dataset_manager.train import train_experiment
from dataset_manager.approve import request_approval, approve
from dataset_manager.status import read_status
from dataset_manager.storage import assert_store_allowed, app_dir, StorePathError


@pytest.fixture
def store(tmp_path):
    store = tmp_path / "dataset_manager_store"
    initialize_store(store)
    return store


def test_store_rejects_project_root(tmp_path):
    with pytest.raises(StorePathError):
        assert_store_allowed(app_dir())


def test_init_and_approved_sources(store):
    status = read_status(store)
    source_ids = {row["source_id"] for row in status["sources"]}
    assert "cic-ids2017" in source_ids
    assert "cse-cic-ids2018" in source_ids


def test_cic_ddos2019_license_metadata_and_validator(store):
    from dataset_manager.registry import source_by_id
    from dataset_manager.validate import license_result

    source = source_by_id("cic-ddos2019")
    assert "CICDDoS2019" in source.license_name
    assert "cite" in source.license_name
    status, detail = license_result(source.license_name, source.allowed_use)
    assert status == "pass"
    assert "CICDDoS2019" in detail


def test_cic_ddos2019_archive_registration_hashes_and_chronological_roles(store, tmp_path):
    import hashlib
    import zipfile

    from dataset_manager.download import import_local_archive
    from dataset_manager.errors import LeakageError
    from dataset_manager.registry import source_by_id
    from dataset_manager.splits import enforce_role, load_policy, role_for_filename

    archive = tmp_path / "CSV-01-12.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(
            "01-12/DrDoS_DNS.csv",
            "Timestamp,Flow Duration,Label\n2019-01-12 10:00:00,20,DrDoS_DNS\n",
        )
        zipped.writestr(
            "01-12/TFTP.csv",
            "Timestamp,Flow Duration,Label\n2019-01-12 11:00:00,30,TFTP\n",
        )

    imported = import_local_archive(store, "cic-ddos2019", archive)
    connection = connect(store)
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (imported["dataset_id"],),
        ).fetchone()
        registered_files = connection.execute(
            "SELECT relative_name, role, sha256 FROM dataset_files WHERE dataset_id = ?",
            (imported["dataset_id"],),
        ).fetchall()
        policy = load_policy(connection, imported["dataset_id"])
    finally:
        connection.close()

    assert imported["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert imported["sha256_provenance"] == "computed_locally_from_user_supplied_archive"
    assert imported["publisher_checksum"] is None
    assert dataset["sha256"] == imported["sha256"]
    assert dataset["origin"] == "user_supplied_external"
    assert {row["relative_name"] for row in registered_files} == {
        "01-12/DrDoS_DNS.csv",
        "01-12/TFTP.csv",
    }
    assert {row["role"] for row in registered_files} == {"test"}
    assert len(policy["test"]) == 2
    assert policy["train"] == []
    assert policy["validation"] == []
    assert role_for_filename("01-12/DrDoS_DNS.csv", source_by_id("cic-ddos2019")) == "test"
    assert role_for_filename("03-11/Portmap.csv", source_by_id("cic-ddos2019")) == "train"
    with pytest.raises(LeakageError, match="later CIC-DDoS2019 test day"):
        enforce_role(
            source_by_id("cic-ddos2019"),
            "01-12/DrDoS_DNS.csv",
            "train",
        )

    duplicate = import_local_archive(store, "cic-ddos2019", archive)
    assert duplicate["status"] == "skipped_duplicate"
    assert duplicate["dataset_id"] == imported["dataset_id"]


def test_cic_ddos2019_streams_full_label_inventory_during_validation(store, tmp_path):
    import zipfile

    from dataset_manager.download import import_local_archive

    archive = tmp_path / "CSV-01-12.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(
            "01-12/DrDoS_DNS.csv",
            "Timestamp,Flow Duration,Label\n"
            "2019-01-12 10:00:00,20,DrDoS_DNS\n"
            "2019-01-12 10:01:00,21,BENIGN\n",
        )

    imported = import_local_archive(store, "cic-ddos2019", archive)
    validated = validate_dataset(store, imported["dataset_id"], sample_rows_per_file=1)

    assert validated["status"] == "validated"
    assert validated["rows"] == 2
    connection = connect(store)
    try:
        inventory = connection.execute(
            """
            SELECT result, details FROM validations
            WHERE dataset_id = ? AND check_name = 'label_inventory'
            ORDER BY validation_id DESC LIMIT 1
            """,
            (imported["dataset_id"],),
        ).fetchone()
    finally:
        connection.close()
    assert inventory["result"] == "pass"
    assert json.loads(inventory["details"])["counts"] == {"DrDoS_DNS": 1, "BENIGN": 1}


def test_discovery_validation_and_feature_map(store):
    app_dir = Path(__file__).resolve().parents[1]
    search_dir = app_dir / "testing-data" / "cic-ids2017" / "original"
    discovered = discover_local_cic(store, [search_dir])
    assert discovered["status"] == "discovered"
    assert len(discovered["files"]) == 8

    validated = validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    assert validated["status"] in {"validated", "validation_failed"}
    mapped = map_dataset_features(store, "cic-ids2017-local", sample_rows=5)
    assert mapped["status"] in {"mapped", "quarantined"}


def _write_synthetic_cic_dir(base: Path) -> Path:
    """Create tiny synthetic CIC-IDS2017 day CSVs for fast, isolated unit tests."""
    cic_dir = base / "synthetic_cic"
    cic_dir.mkdir(parents=True, exist_ok=True)
    header = "Destination Port,Flow Duration,Total Fwd Packets,Label\n"

    (cic_dir / "Monday-WorkingHours.pcap_ISCX.csv").write_text(
        header
        + "80,100,2,BENIGN\n"
        + "443,120,3,BENIGN\n"
        + "8080,140,4,BENIGN\n"
        + "53,90,1,BENIGN\n",
        encoding="utf-8",
    )
    (cic_dir / "Tuesday-WorkingHours.pcap_ISCX.csv").write_text(
        header
        + "22,5000,15,FTP-Patator\n"
        + "22,5100,16,FTP-Patator\n"
        + "22,6000,18,SSH-Patator\n"
        + "22,6100,19,SSH-Patator\n"
        + "80,110,2,BENIGN\n",
        encoding="utf-8",
    )
    (cic_dir / "Wednesday-workingHours.pcap_ISCX.csv").write_text(
        header
        + "80,200,5,BENIGN\n"
        + "443,210,4,BENIGN\n"
        + "80,99999,50,DoS Hulk\n"
        + "80,88888,40,DoS GoldenEye\n",
        encoding="utf-8",
    )
    for test_name in (
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ):
        (cic_dir / test_name).write_text(
            header
            + "80,300,3,BENIGN\n"
            + "80,77777,60,DDoS\n",
            encoding="utf-8",
        )
    return cic_dir


def test_training_never_evaluates_test(store, tmp_path):
    search_dir = _write_synthetic_cic_dir(tmp_path)
    discover_local_cic(store, [search_dir])
    validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    map_dataset_features(store, "cic-ids2017-local", sample_rows=5)

    result = train_experiment(
        store,
        "cic-ids2017-local",
        n_estimators=4,
        per_class_limit=20,
        validation_per_class_limit=None,
    )

    assert result["test_evaluated"] is False
    assert result["test_metrics"] is None
    status = read_status(store)
    experiment = next(
        row for row in status["experiments"]
        if row["experiment_id"] == result["experiment_id"]
    )
    assert experiment["status"] == "trained"
    assert not any(m["split_name"] == "test" for m in status["metrics"])


def test_approval_does_not_install(store, tmp_path, monkeypatch):
    import dataset_manager.evaluate as evaluation_module
    from dataset_manager.evaluate import evaluate_experiment
    from dataset_manager.errors import DatasetManagerError

    search_dir = _write_synthetic_cic_dir(tmp_path)
    discover_local_cic(store, [search_dir])
    validate_dataset(store, "cic-ids2017-local", sample_rows_per_file=20)
    map_dataset_features(store, "cic-ids2017-local", sample_rows=5)

    result = train_experiment(
        store,
        "cic-ids2017-local",
        n_estimators=4,
        per_class_limit=20,
        validation_per_class_limit=None,
    )

    original_load_split = evaluation_module.load_split

    def assert_reserved_before_second_evaluation(*args, **kwargs):
        report_path = next((store / "experiments").glob("*/metrics.json"))
        assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "evaluation_started"
        with pytest.raises(DatasetManagerError, match="already been evaluated or reserved"):
            evaluate_experiment(store, result["experiment_id"])
        return original_load_split(*args, **kwargs)

    monkeypatch.setattr(evaluation_module, "load_split", assert_reserved_before_second_evaluation)
    eval_result = evaluate_experiment(store, result["experiment_id"])
    assert eval_result["split"] == "test"
    assert eval_result["used_for_selection"] is False

    # Re-evaluating the same experiment must fail closed
    with pytest.raises(DatasetManagerError, match="already been evaluated"):
        evaluate_experiment(store, result["experiment_id"])

    pending = request_approval(store, result["experiment_id"])
    assert pending["decision"] == "pending"
    approved = approve(store, result["experiment_id"])
    assert approved["decision"] == "approved"
    assert approved["installed"] is False
