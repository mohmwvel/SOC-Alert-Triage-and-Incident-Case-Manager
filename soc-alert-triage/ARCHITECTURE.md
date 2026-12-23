# SOC Architecture

```text
CIC-IDS2017 capture CSV
        |
        v
Chunked CSV ingestion -> numeric feature extraction -> Extra Trees model
        |                                                   |
        |                                                   v
        |                                      predicted category
        |                                                   |
        v                                                   v
Original data preserved                         SOC alert adaptation
testing-data/cic-ids2017/original/             alert_id, severity, description,
                                                destination port, MITRE mapping
                                                        |
                                                        v
                                                Streamlit dashboard
                                                alert list and review
                                                notes and escalation
                                                incident cases
                                                audit and reports
```

## Components

- `app.py`: Streamlit interface and user workflow.
- `triage.py`: CSV validation, feature conversion, priority calculation, reviews, cases, audit and reports.
- `cic_ids2017.py`: CIC download/extraction, strict split, preprocessing, model training, evaluation and run history.
- `data/alerts.csv`: existing synthetic production-style sample.
- `testing-data/cic-ids2017/original/`: unchanged CIC benchmark CSV files.
- `testing-data/cic-ids2017/cic_ids2017_alerts.csv`: adapted CIC alerts.
- `testing-data/cic-ids2017/cic_ids2017_report.json`: metrics and confusion matrices.

## Evaluation boundary

The model receives only numeric CIC flow features. `Label`, timestamps and IP identity fields are excluded from inference. Labels are used for training and later ground-truth evaluation.
