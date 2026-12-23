# SOC Alert Triage and Incident Case Manager

A simple university project for learning how a Security Operations Centre (SOC) handles alerts.

# 🚨 OFFICIAL SOC TESTING DATASET — CIC-IDS2017

**CIC-IDS2017 is this project's official benchmark dataset** for testing SOC detection rules, network threat detection and alert generation.

- **Official dataset:** https://www.unb.ca/cic/datasets/ids-2017.html
- **Archive:** `MachineLearningCSV.zip`
- **Supported attack categories:** DDoS, DoS, Brute Force (FTP/SSH), Port Scan, Bot, Web Attack, Infiltration and Heartbleed.
- **Negative class:** BENIGN traffic.
- **Detection method:** A feature-based Extra Trees machine-learning classifier.
- **Inference rule:** The CIC `Label` column is not used to detect traffic. It is used only for model training and ground-truth evaluation.

> **WARNING: CIC-IDS2017 is testing data, not live production traffic.** It must not replace production records or be treated as evidence of activity in a live environment.

## Download and setup

Open a terminal in `soc-alert-triage`:

```powershell
python cic_ids2017.py download
python cic_ids2017.py extract
```

If the official server is unavailable, download `MachineLearningCSV.zip` manually from the official page and place it at:

```text
soc-alert-triage/testing-data/cic-ids2017/MachineLearningCSV.zip
```

Then run `python cic_ids2017.py extract`.

Original CSV files are preserved under `testing-data/cic-ids2017/original/`. The existing project schema does not replace original data; the derived alert CSV is `testing-data/cic-ids2017/cic_ids2017_alerts.csv`.

## Run CIC-IDS2017 tests

```powershell
python cic_ids2017.py test --force
python cic_ids2017.py report
python -m pytest -q
```

The test command processes the original CSV files in 100,000-row chunks, trains or loads the feature-based classifier, generates alerts, compares predictions with CIC labels and writes `testing-data/cic-ids2017/cic_ids2017_report.json`.

## Use CIC-IDS2017 in Streamlit

Start the app:

```powershell
streamlit run app.py
```

The sidebar provides quick shortcuts for:

- **CIC DDoS**
- **CIC Port Scan**
- **All CIC-IDS2017 files**
- **Synthetic**

All-file loading uses the prepared adapted alert file in chunks and shows loading progress and estimated completion time. The alert table displays at most 500 rows, and alert review uses paged selection to keep the interface responsive.

The review page supports analyst decisions, notes, escalation status (`Not escalated`, `Escalated`, `Closed`) and incident cases. CIC alerts also show a model feature explanation based on the classifier's important numeric flow fields.

## Reset testing data

```powershell
python cic_ids2017.py reset
# Delete extracted originals, report, adapted alerts and the model

python cic_ids2017.py reset --all
# Delete the archive too
```

The Streamlit sidebar also has a confirmed CIC testing-data reset control.

## Evaluation summary

The current Extra Trees model uses 78 numeric CIC flow features. It does not use `Label`, IP addresses or timestamps as inference features.

### Audit methodology

- Training capture days: Monday, Tuesday and Wednesday.
- Testing capture days: Thursday and Friday.
- Training and testing files are disjoint; no capture day appears in both sets.
- Duplicate feature-and-label records within the training set are removed.
- Duplicate test records found in training are removed before testing.
- Duplicate records within the test set are removed.
- Median imputation is fitted inside the model training pipeline from training data only.
- The original CIC label is used for training and later for ground-truth evaluation, never for a prediction.

### Verified strict unseen-day results

The strict test evaluated 995,023 unique Thursday-Friday records after duplicate removal.

- True positives: 54,215
- False positives: 7,361
- False negatives: 168,752
- True negatives: 764,695
- Precision: 88.05%
- Recall/detection rate: 24.32%
- F1: 38.11%
- False-positive rate: 0.95%

### Old versus new evaluation

| Metric | Previous mixed-dataset evaluation | Strict unseen-day evaluation |
|---|---:|---:|
| Total evaluated records | 2,830,743 | 995,023 |
| Detection rate | 97.48% | 24.32% |
| False-positive rate | 5.92% | 0.95% |

The strict evaluation is the honest model benchmark: performance dropped substantially on unseen capture days. This is a result of day-level distribution differences, not a successful optimization against the test set.

### Verified model comparison

| Model | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| ExtraTrees-40 | 97.03% | 18.44% | 30.99% | 0.16% |
| ExtraTrees-80 | 97.73% | 11.03% | 19.82% | 0.07% |
| HistGradientBoosting-100 | 62.37% | 0.48% | 0.96% | 0.08% |
| RandomForest-80 | 59.96% | 0.12% | 0.24% | 0.02% |

ExtraTrees-80 is now the selected live feature detector by validation metrics. Training used Monday-Tuesday, validation used Wednesday and testing used Thursday-Friday. The test set was never used to tune or select the model.

The DDoS and Port Scan validation thresholds were both 1.0, so no threshold recovery was activated. This is reported honestly rather than presenting an unverified recall improvement.

The JSON report includes a multiclass confusion matrix, per-attack precision/recall/F1/support, binary SOC metrics and duplicate counts:

- `testing-data/cic-ids2017/cic_ids2017_report.json`

## Why this project is useful

An alert is only a sign that something might need checking. It is not proof of an attack. This app helps an analyst:

1. view alerts;
2. filter and search alerts;
3. find missing or unreadable data;
4. give each alert a review decision;
5. group alerts into incidents;
6. keep an alert timeline; and
7. make TXT, PDF and CSV reports.

All people, systems and addresses are synthetic (made for this project). The app does not connect to a real security system.

## Current application status

The Streamlit app contains five tabs:

1. **Dashboard**
2. **Alert list**
3. **Review an alert**
4. **Incident cases**
5. **Dataset Manager**

Supported CSV uploads:

- Existing SOC alert CSV files using `alert_id`, `timestamp`, `source`, `username`, `host`, `source_ip`, `event_type`, `description` and `severity_hint`.
- CIC-IDS2017 Machine Learning CSV files containing flow-feature columns and a `Label` column.
- Unsupported personnel or unrelated CSV files are rejected with a clear schema warning.

The Data mode selector separates benchmark testing from the production guardrail. CIC benchmark CSV files are rejected in Production guardrail mode.

## Dataset Manager

The isolated Dataset Manager uses `dataset_manager_store/` and a SQLite catalog.
It provides discovery, validation, feature mapping, chronological split policy,
train-only experiments, explicit held-out evaluation and non-installing approval records.

```powershell
python -m dataset_manager init
python -m dataset_manager discover --search-dir testing-data\cic-ids2017\original
python -m dataset_manager validate --dataset cic-ids2017-local --sample-rows 10000
python -m dataset_manager map --dataset cic-ids2017-local
python -m dataset_manager train --dataset cic-ids2017-local --estimators 20 --per-class-limit 2000
python -m dataset_manager status
python -m dataset_manager evaluate --experiment EXPERIMENT_ID
```

`train` does not open the held-out test split. `evaluate` is a separate explicit action.
Approval records a decision but does not install or activate the experimental model.

## Simple setup

Open a terminal in `soc-alert-triage`.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local link Streamlit prints, normally `http://localhost:8501`.

## Run tests

```powershell
python -m pytest -q
```

Current verified result: **39 passed, 2 skipped**. The two skipped tests avoid expensive
full CIC training in the unit suite. The external Playwright smoke test verifies the
five Streamlit tabs and can be run separately:

```powershell
python ui_smoke_test.py
```

## Main features

- **Dashboard:** shows alert totals, review totals and open cases.
- **Priority score:** ranks work so important alerts are seen first.
- **Search:** searches all alert text for every word entered.
- **Data quality:** keeps alerts with missing or unreadable values, and clearly marks each problem.
- **Reviews:** saves True Positive, False Positive or Needs Review decisions and notes.
- **Audit trail:** keeps a timestamped append-only history of analyst decisions and escalation changes.
- **Case history:** records case creation, status changes and alert additions.
- **Related alerts:** finds alerts by category and destination port.
- **MITRE mapping:** links supported categories to ATT&CK technique IDs.
- **Presentation charts:** model-comparison recall/F1 and selected confusion matrix.
- **Evaluation PDF:** downloadable CIC metrics report.
- **Production guardrail:** rejects benchmark files when production mode is selected.
- **Weak-class analysis:** DDoS/Port Scan thresholds are tuned only on Wednesday validation data; 1.0 means no unsafe recovery threshold was activated.
- **Cases:** links several alerts, assigns an owner and status, and edits case details.
- **Timeline:** puts dated alerts in time order and places undated alerts at the end.
- **Reports:** downloads one case as TXT/PDF or exports all cases as CSV.
- **CSV upload:** lets a user try another alert file in the browser.

## How priority is calculated

The priority score is a decision-support number, not an automatic verdict:

- high severity hint: 60 points;
- medium severity hint: 35 points;
- low severity hint: 15 points;
- data problem: plus 15 points;
- not reviewed or needs review: plus 10 points.

The score is limited to 100. Scores 70-100 are High, 40-69 are Medium and 0-39 are Low.

## Project files

| File | Purpose |
|---|---|
| `soc-alert-triage/app.py` | Streamlit web interface |
| `soc-alert-triage/triage.py` | Data loading, checks, filters, cases and reports |
| `soc-alert-triage/tests/test_triage.py` | Automated unit tests |
| `soc-alert-triage/data/alerts.csv` | 20 synthetic alert records |
| `soc-alert-triage/data/DATA_DICTIONARY.md` | Explanation of every alert column |
| `soc-alert-triage/data/reviews.csv` | Saved reviews (created when used) |
| `soc-alert-triage/data/cases.csv` | Saved cases (created when used) |

## University presentation ideas

Explain this system using:

1. the SOC alert life cycle;
2. the difference between data quality and threat quality;
3. why alerts may be false positives;
4. how case timelines help incident response;
5. why an analyst must make and record decisions; and
6. why the priority formula is transparent and can be changed.

A strong extra point is that the app keeps bad data instead of silently deleting it. This helps the analyst know that an alert needs a data fix.
