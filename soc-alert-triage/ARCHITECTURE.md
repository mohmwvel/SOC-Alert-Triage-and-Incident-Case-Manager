# SOC Architecture

```text
CIC-IDS2017 CSV --------------------------> CIC-IDS2017 detector selection
                                              default: frozen ExtraTrees baseline
                                              optional: existing CIC experiments
                                                          |
CIC-DDoS2019 CSV -------------------------> experimental binary HGB detector
                                                          |
                                                          v
                                                SOC alert adaptation
                                                alert_id, severity, provenance,
                                                description, MITRE mapping
                                                          |
                                                          v
                                                Streamlit dashboard
                                                alert list and review
                                                notes and escalation
                                                incident cases
                                                audit and reports

Original benchmark data is preserved under testing-data/ or the
Git-ignored dataset_manager_store/.
```

## Components

- `app.py`: Streamlit interface and user workflow.
- `detector_service.py`: detector registry, pinned artifact checks, and chunk scorers.
- `triage.py`: explicit dataset routing, CSV validation, feature conversion, alert IDs, priority calculation, reviews, cases, audit and reports.
- `cic_ids2017.py`: CIC download/extraction, strict split, preprocessing, model training, evaluation and run history.
- `dataset_manager_store/experimental_binary_runs/`: versioned CIC-DDoS2019 development model, feature contract, configuration, and validation metrics; imported datasets and the local catalog remain ignored.
- `data/alerts.csv`: existing synthetic production-style sample.
- `testing-data/cic-ids2017/original/`: unchanged CIC benchmark CSV files.
- `testing-data/cic-ids2017/cic_ids2017_alerts.csv`: adapted CIC alerts.
- `testing-data/cic-ids2017/cic_ids2017_report.json`: metrics and confusion matrices.

## Evaluation boundary

The CIC-IDS2017 live baseline remains the default and is not changed by the DDoS integration. CIC-DDoS2019 input must be selected explicitly and is routed to its separate, hash-pinned experimental binary model. Both models receive only their ordered 78 numeric features; `Label` is not used for inference. The DDoS model emits binary malicious alerts, not attack-family classifications. Its saved validation used a previously evaluated test-only partition, so its score is not independent generalization evidence or production-readiness evidence.
