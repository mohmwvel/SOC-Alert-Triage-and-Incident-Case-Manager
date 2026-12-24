"""Approved official dataset sources.

Discovery checks this allowlist. It does not search the web and it does not
accept a caller-supplied publisher.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    publisher: str
    official_page: str
    schema_family: str
    license_name: str
    allowed_use: str
    download_url: str | None
    checksum_sha256: str | None
    label_column: str
    excluded_columns: tuple[str, ...]
    required_columns: tuple[str, ...]
    train_files: tuple[str, ...]
    validation_files: tuple[str, ...]
    test_files: tuple[str, ...]
    protected_test_files: tuple[str, ...]


_CIC_EXCLUDED = ("Label", "Timestamp", "Source IP", "Destination IP")
_CIC_DDOS2019_EXCLUDED = (
    "Label",
    "Timestamp",
    "Source IP",
    "Destination IP",
    "Flow ID",
    "Unnamed: 0",
)


def _cic_ids2017_spec() -> SourceSpec:
    protected = (
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    )
    return SourceSpec(
        source_id="cic-ids2017",
        publisher="UNB Canadian Institute for Cybersecurity",
        official_page="https://www.unb.ca/cic/datasets/ids-2017.html",
        schema_family="cic-flowmeter",
        license_name=(
            "UNB CIC dataset terms for academic and research use. "
            "See the official dataset page."
        ),
        allowed_use="academic-research",
        download_url="http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCSV.zip",
        checksum_sha256=None,
        label_column="Label",
        excluded_columns=_CIC_EXCLUDED,
        required_columns=("Label",),
        train_files=(
            "Monday-WorkingHours.pcap_ISCX.csv",
            "Tuesday-WorkingHours.pcap_ISCX.csv",
        ),
        validation_files=("Wednesday-workingHours.pcap_ISCX.csv",),
        test_files=protected,
        protected_test_files=protected,
    )


def approved_sources() -> tuple[SourceSpec, ...]:
    """Return the fixed official-source allowlist."""
    cic = _cic_ids2017_spec()
    research = "academic-research"
    cic_license = (
        "UNB CIC dataset terms for academic and research use. "
        "See the official dataset page."
    )
    ddos2019_license = (
        "CICDDoS2019 may be redistributed, republished, and mirrored in any form; "
        "any use or redistribution must cite the dataset and its related published paper."
    )
    unsw_license = (
        "UNSW Canberra research dataset terms. See the official project page."
    )
    return (
        cic,
        SourceSpec(
            source_id="cse-cic-ids2018",
            publisher="UNB Canadian Institute for Cybersecurity",
            official_page="https://www.unb.ca/cic/datasets/ids-2018.html",
            schema_family="cic-flowmeter",
            license_name=cic_license,
            allowed_use=research,
            download_url=None,
            checksum_sha256=None,
            label_column="Label",
            excluded_columns=_CIC_EXCLUDED,
            required_columns=("Label",),
            train_files=(),
            validation_files=(),
            test_files=(),
            protected_test_files=(),
        ),
        SourceSpec(
            source_id="cic-ddos2019",
            publisher="UNB Canadian Institute for Cybersecurity",
            official_page="https://www.unb.ca/cic/datasets/ddos-2019.html",
            schema_family="cic-flowmeter",
            license_name=ddos2019_license,
            allowed_use=research,
            download_url=None,
            checksum_sha256=None,
            label_column="Label",
            excluded_columns=_CIC_DDOS2019_EXCLUDED,
            required_columns=("Label", "Timestamp"),
            train_files=(),
            validation_files=(),
            test_files=(),
            protected_test_files=(),
        ),
        SourceSpec(
            source_id="nsl-kdd",
            publisher="UNB Canadian Institute for Cybersecurity",
            official_page="https://www.unb.ca/cic/datasets/nsl.html",
            schema_family="nsl-kdd",
            license_name=cic_license,
            allowed_use=research,
            download_url=None,
            checksum_sha256=None,
            label_column="label",
            excluded_columns=("label",),
            required_columns=("label",),
            train_files=(),
            validation_files=(),
            test_files=(),
            protected_test_files=(),
        ),
        SourceSpec(
            source_id="unsw-nb15",
            publisher="UNSW Canberra",
            official_page="https://research.unsw.edu.au/projects/unsw-nb15-dataset",
            schema_family="unsw-nb15",
            license_name=unsw_license,
            allowed_use=research,
            download_url=None,
            checksum_sha256=None,
            label_column="label",
            excluded_columns=("label",),
            required_columns=("label",),
            train_files=(),
            validation_files=(),
            test_files=(),
            protected_test_files=(),
        ),
    )


def source_by_id(source_id: str) -> SourceSpec:
    for spec in approved_sources():
        if spec.source_id == source_id:
            return spec
    raise KeyError(source_id)
