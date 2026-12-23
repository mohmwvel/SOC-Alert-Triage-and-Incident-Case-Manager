# SOC Alert Triage and Incident Case Manager

This app is a small SOC practice project. It helps an analyst review alerts, record decisions, build cases and create reports.

# 🚨 OFFICIAL SOC TESTING DATASET — CIC-IDS2017

**CIC-IDS2017 is the project's official benchmark dataset** for testing SOC detection rules, network threat detection and alert generation.

- Official dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- Supported categories: DDoS, DoS, FTP/SSH Brute Force, Port Scan, Bot, Web Attack, Infiltration and Heartbleed
- The data is benchmark testing traffic, not live production traffic.
- Detection is performed with an Extra Trees feature-based machine-learning model using 78 numeric flow fields.
- The CIC `Label` column is not used during detection/inference.

```powershell
python cic_ids2017.py download
python cic_ids2017.py extract
python cic_ids2017.py test --force
python cic_ids2017.py report
```

In Streamlit, use the sidebar to load:

- **CIC DDoS**
- **CIC Port Scan**
- **All CIC-IDS2017 files**
- **Synthetic**

All-file loading uses the prepared adapted alert CSV in chunks with progress and ETA. Tables show at most 500 rows, and alert review is paged for large datasets.

The review page supports:

- Analyst decisions and notes
- Timestamped append-only analyst audit history
- Escalation status and closed-alert workflow
- Escalation status: Not escalated, Escalated or Closed
- Incident cases
- Per-alert feature explanations
- Duplicate import protection and reset controls
- Visual model-comparison charts and selected-model confusion-matrix table
- Downloadable CIC evaluation PDF
- Production guardrail mode that rejects CIC benchmark Label-column files
- External Playwright browser smoke test
- Validation-tuned DDoS/Port Scan thresholds; no unsafe threshold is activated when Wednesday support is insufficient
- Append-only analyst and case audit history
- Related-alert matching and MITRE ATT&CK category mapping
- Data-quality summary and CSV audit export
- Evaluation run history and architecture documentation

Original files are preserved unchanged in `testing-data/cic-ids2017/original/`. Reset with `python cic_ids2017.py reset`; add `--all` to remove the downloaded ZIP too.

> **WARNING: This is testing data, not live production traffic.**

## Verified evaluation methodology

The strict benchmark trains on Monday-Wednesday capture files and tests on disjoint Thursday-Friday capture files. Duplicate flow records are removed within training, between training and testing, and within testing.

Verified unseen-day results:

- 995,023 test records
- Precision: 88.05%
- Recall/detection rate: 24.32%
- F1: 38.11%
- False-positive rate: 0.95%
- True positives: 54,215
- False positives: 7,361
- False negatives: 168,752
- True negatives: 764,695

The report also contains the multiclass confusion matrix and per-attack precision, recall, F1 and support.

## Verified model comparison

A separate cross-day runner compared Extra Trees with Random Forest and Histogram Gradient Boosting:

| Model | Test precision | Test recall | Test F1 | Test FPR |
|---|---:|---:|---:|---:|
| ExtraTrees-40 | 97.03% | 18.44% | 30.99% | 0.16% |
| ExtraTrees-80 | 97.73% | 11.03% | 19.82% | 0.07% |
| HistGradientBoosting-100 | 62.37% | 0.48% | 0.96% | 0.08% |
| RandomForest-80 | 59.96% | 0.12% | 0.24% | 0.02% |

The comparison used Monday-Tuesday for training, Wednesday for validation and Thursday-Friday for testing. The test set was not used for tuning or model selection. ExtraTrees-80 was selected using the Wednesday validation metrics.

Validation-tuned DDoS and Port Scan thresholds were also evaluated. Both thresholds were 1.0, so no unsafe class-specific recovery threshold was activated.

Details: `testing-data/cic-ids2017/model_comparison.json`

## Start the app

Open this folder in a terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

The app has five tabs:

1. Dashboard
2. Alert list
3. Review an alert
4. Incident cases
5. Dataset Manager

Upload a valid SOC alert CSV or a CIC-IDS2017 MachineLearning CSV. An unrelated
CSV is rejected with a clear schema warning.

## Dataset Manager CLI

The isolated Dataset Manager stores data under `dataset_manager_store/`. It never
changes the live SOC detector.

```powershell
python -m dataset_manager init
python -m dataset_manager discover --search-dir testing-data\cic-ids2017\original
python -m dataset_manager validate --dataset cic-ids2017-local --sample-rows 10000
python -m dataset_manager map --dataset cic-ids2017-local
python -m dataset_manager train --dataset cic-ids2017-local --estimators 20 --per-class-limit 2000
python -m dataset_manager status
python -m dataset_manager evaluate --experiment EXPERIMENT_ID
```

`train` trains only on the registered train/validation split and does not open
the held-out test split. `evaluate` is a separate explicit action that opens test
data once. Approval records a decision and never installs or activates the model.

## Run tests

```powershell
python -m pytest -q
```

Current verified result: **39 passed, 2 skipped**. Run the external UI smoke test
with `python ui_smoke_test.py`.

## Features

- Dashboard with alert and case counts
- Host, severity, text and priority filters
- Alert data-quality warnings
- Saved analyst decisions and notes
- Case creation, editing and status changes
- Alert timeline
- TXT and PDF case reports
- CSV export for all cases
- CSV upload for a new alert file

## Why an alert priority score exists

The score is a simple way to sort the work queue. It is not proof that an alert is a real attack.

- High severity: 60
- Medium severity: 35
- Low severity: 15
- Data problem: plus 15
- Not reviewed or Needs Review: plus 10

The final score is 0-100:

- 70-100: High
- 40-69: Medium
- 0-39: Low

## Data and safety

The project uses synthetic data. It does not connect to real users, devices or security tools. It keeps broken records instead of silently deleting them so the problem can be reviewed.
