"""Modular SIEM ingestion interface (offline CSV now; FortiSIEM stub documented).

This module NEVER fakes a live SIEM connection. Live connectors must be
implemented against authenticated vendor APIs with proper secrets management.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from detector_service import attach_provenance
from triage import REQUIRED_COLUMNS, load_alerts


@dataclass(frozen=True)
class SIEMConnectionConfig:
    vendor: str
    endpoint_url: str = ""
    api_key_env_var: str = ""
    verify_tls: bool = True
    timeout_seconds: int = 30


class SIEMAdapter(ABC):
    """Abstract interface for importing SOC alerts from external SIEM sources."""

    source_name: str

    @abstractmethod
    def ingest(self, source: object) -> pd.DataFrame:
        """Return alerts normalized to REQUIRED_COLUMNS plus provenance fields."""

    @abstractmethod
    def health_check(self) -> dict:
        """Return adapter readiness status without claiming unverified connectivity."""


class GenericCSVSIEMAdapter(SIEMAdapter):
    """Offline CSV adapter implementing the project SOC alert schema."""

    source_name = "generic_csv_siem"

    def ingest(self, source: str | Path | object) -> pd.DataFrame:
        alerts = load_alerts(source)
        missing = [c for c in REQUIRED_COLUMNS if c not in alerts.columns]
        if missing:
            raise ValueError(f"SIEM CSV missing required columns: {', '.join(missing)}")
        return attach_provenance(
            alerts,
            detector_id=self.source_name,
            model_version="csv-ingest-v1",
            threshold_value="n/a",
            reason_value="Imported via GenericCSVSIEMAdapter",
        )

    def health_check(self) -> dict:
        return {
            "adapter": self.source_name,
            "connected": True,
            "mode": "offline_csv",
            "message": "Ready for local SOC alert CSV ingestion.",
        }


class FortiSIEMAdapterStub(SIEMAdapter):
    """Documented future FortiSIEM REST API adapter stub (NOT implemented).

    Future implementation checklist:
      1. Read credentials from environment/vault (never hardcode secrets).
      2. Query FortiSIEM incident/event REST endpoint over verified TLS.
      3. Map FortiSIEM fields (`eventReceiveTime`, `hostName`, `srcIpAddr`,
         `eventType`, `eventSeverity`) to `REQUIRED_COLUMNS`.
      4. Enforce pagination, rate limiting, and retry backoff.
      5. Attach provenance metadata (`detector`, `model_version`, `detection_timestamp`).
    """

    source_name = "fortisiem_stub"

    def __init__(self, config: SIEMConnectionConfig | None = None) -> None:
        self.config = config or SIEMConnectionConfig(vendor="FortiSIEM")

    def ingest(self, source: object = None) -> pd.DataFrame:
        raise NotImplementedError(
            "FortiSIEM live API ingestion is not implemented in this offline university "
            "prototype. Configure endpoint_url, api_key_env_var, and TLS verification "
            "in a production connector before enabling live polling."
        )

    def health_check(self) -> dict:
        return {
            "adapter": self.source_name,
            "connected": False,
            "mode": "stub_unimplemented",
            "message": (
                "FortiSIEM connector is a documented interface stub only. "
                "No live SIEM connection is active."
            ),
        }


def get_siem_adapter(adapter_id: str) -> SIEMAdapter:
    adapters: dict[str, type[SIEMAdapter]] = {
        "generic_csv_siem": GenericCSVSIEMAdapter,
        "fortisiem": FortiSIEMAdapterStub,
    }
    key = str(adapter_id).strip().lower()
    if key not in adapters:
        raise ValueError(
            f"Unknown SIEM adapter '{adapter_id}'. Available: {', '.join(sorted(adapters))}"
        )
    return adapters[key]()
