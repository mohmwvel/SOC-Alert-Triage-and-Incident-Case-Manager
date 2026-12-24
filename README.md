
<img width="1912" height="862" alt="image" src="https://github.com/user-attachments/assets/50af2599-0a04-41ea-a6a8-58d49618a6f0" />










# SOC Alert Triage and Incident Case Manager

A local academic SOC workflow demonstration. It turns supported CSV inputs into
alerts, helps an analyst review and group those alerts into cases, and exports
case and evaluation reports. It does not connect to a real SIEM, network, or
production environment. **An alert is a signal to investigate, not proof of an
attack.**

> **End-to-end demo:** [DEMO.md](DEMO.md) contains the reproduction steps,
> recorded CIC-DDoS2019 run counts, and screenshots of scoring, alert triage,
> case creation, and PDF export.

# 🚨 OFFICIAL SOC TESTING DATASET — CIC-IDS2017

**CIC-IDS2017 is the project's official benchmark dataset** for testing
feature-based detection, alert generation, and SOC triage workflows.

- Official dataset page: <https://www.unb.ca/cic/datasets/ids-2017.html>
- Archive: `MachineLearningCSV.zip`
- The benchmark includes BENIGN traffic and multiple attack labels, including
  DDoS, DoS, Brute Force, Port Scan, Bot, Web Attack, Infiltration, and
  Heartbleed.
- **This is benchmark data, not live production traffic.**

> **Important model limitation:** CIC-IDS2017 contains many attack families,
> but the app's frozen default ExtraTrees model has only `BENIGN` and
> `Brute Force` output classes. It does not identify DDoS or the other families.
> A final dashboard smoke test on the Friday DDoS capture generated 125
> Brute-Force predictions among 225,745 rows and detected none of its 128,027
> DDoS-labelled rows. Do not describe the default detector as an all-family
> CIC-IDS2017 classifier.

## What is included

- Streamlit dashboard with summary metrics, alert list, search and filters.
- CSV validation and routing for synthetic alerts, CIC-IDS2017, and the
  explicitly selected experimental CIC-DDoS2019 profile.
- Analyst decisions, notes, escalation status, and a local audit trail.
- Incident case creation, ownership/status updates, and alert timelines.
- TXT, PDF, and CSV report exports.
- An isolated Dataset Manager for provenance, validation, feature mapping, and
  optional train/validation/test experiments.

## Architecture

```text
CSV input
  ├─ existing SOC alert schema ─────────────────────────┐
  ├─ CIC-IDS2017 ─ frozen ExtraTrees default detector ──┤
  └─ CIC-DDoS2019 ─ experimental binary HGB detector ───┤
                                                        v
                           shared alert validation and provenance
                                          |
                Dashboard → review/audit → incident cases → reports
```

The app has five tabs: Dashboard, Alert list, Review an alert, Incident cases,
and Dataset Manager. `app.py` provides the UI; `triage.py` handles CSV
adaptation, alert review, cases, audit, and reporting; `detector_service.py`
owns detector selection and model/artifact checks. Dataset Manager records
provenance and experiments in a local SQLite catalog. See
[the architecture notes](soc-alert-triage/ARCHITECTURE.md).

### Detection models and evidence

| Route | Model and input | Status and limitations |
|---|---|---|
| CIC-IDS2017 app default | Frozen `ExtraTrees-80` pipeline (`SimpleImputer` + `ExtraTreesClassifier`), 78 ordered numeric flow features, output classes `BENIGN` and `Brute Force`. The CIC `Label` column is not an inference feature. | Default benchmark detector, not a production-ready SOC model. It does not have DDoS or other attack-family output classes. The recorded cross-day baseline report gives 11.03% recall and 0.07% FPR; see the local `baseline_extratrees80.json`. |
| Offline `cic_ids2017.py` benchmark pipeline | Separate `cic_feature_classifier.joblib`; the script maps CIC labels to benchmark categories and reports held-out results. It is not the dashboard's frozen default model. | The saved strict file-day report records 995,023 evaluated rows, 24.32% binary detection rate, and 0.95% FPR. Its training/test split and duplicate handling are described in that report. `test --force` retrains this separate benchmark artifact and rewrites reports. |
| CIC-DDoS2019 dashboard profile | Saved median-imputed `HistGradientBoosting` binary pipeline; exactly 78 ordered features; predicts `BENIGN` or `MALICIOUS`. The app adapts a malicious prediction to a generic `DDoS` alert; it does not classify attack families. | **Experimental only.** The development/validation run reused the `CSV-01-12` partition that had already been used for external evaluation. Its validation score is not independent generalization evidence or production-readiness evidence. |
| Other CIC-IDS2017 experiments | Optional IsolationForest and dual-layer routes. | Disabled by default; benchmark experiments only, not replacements for the frozen default detector. |

As a functional smoke test, the registered CIC-DDoS2019 `UDPLag.csv` file
processed 370,605 rows: 366,674 generic malicious alerts and 3,931 benign
predictions (threshold 0.50; zero invalid rows). This is a single file from the
previously used test-only partition, **not an independent performance result**.
The model does not identify DDoS attack families. CIC-IDS2017 MachineLearning
CSVs may not contain timestamps or IP addresses; the app marks missing
metadata rather than inventing it.

### Dataset Manager boundary

Dataset Manager writes only to `dataset_manager_store/`; its experimental
models are not installed into the SOC detector. The imported CIC-DDoS2019
`CSV-01-12.zip` is a test-only partition: its registered files must stay in the
test role and must not be used to train, tune, or build a training feature map.
Use it only for the already-supported external evaluation and experimental
benchmark route. A future training experiment needs separately registered,
authorized training and validation data with verified provenance and roles.

## Technologies

- Python, pandas, NumPy, and scikit-learn for CSV processing and ML pipelines.
- Streamlit for the local web UI.
- SQLite for the isolated Dataset Manager catalog.
- ReportLab for PDF reports.
- pytest for automated tests; Playwright is used by the optional browser smoke
  test.

Python **3.10 or later** is recommended. Dependencies are listed in
`soc-alert-triage/requirements.txt`.

## Installation and run

From the repository root in PowerShell:

```powershell
Set-Location .\soc-alert-triage
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.
Pinned model bundles and their feature/configuration files are included in the
repository; raw benchmark CSVs, archives, the local Dataset Manager catalog,
and analyst state are not. The optional `SOC_AUTH_PASSWORD` environment
variable enables a demo password gate; it is disabled by default and is not
enterprise authentication.

### Versioned model artifacts and local datasets

The small model binaries, feature contracts, JSON manifests, and benchmark
reports are included so a clean clone can run the shipped detector routes
without downloading or retraining a model:

- CIC-IDS2017 dashboard default:
  `testing-data/cic-ids2017/best_feature_classifier.joblib`,
  `best_feature_columns.json`, and `best_feature_thresholds.json`.
  The model's pinned SHA-256 is
  `f29375786ff04da745b47dc9e3865ef65f081af0d09a0807b248e1bcb6dbd77e`.
- Separate offline CIC-IDS2017 pipeline:
  `cic_feature_classifier.joblib` and its feature list are also included; this
  is not the dashboard's default model. Optional CIC experiments and their
  small JSON results are under `testing-data/cic-ids2017/controlled_experiment_v1/`.
- CIC-DDoS2019 development model:
  `dataset_manager_store/experimental_binary_runs/cic-ddos2019-binary-dev-20261224T012830Z-a66ee56c/`
  contains the model, configuration, feature contract, and validation metrics.
  Its pinned model SHA-256 is
  `3540451fd460fed8687975ebebac489cb96c77806cc85c05a7965fcd459e6e01`.
  **It remains experimental:** validation reused a previously evaluated,
  test-only partition and is not independent generalization evidence.

Raw CSVs and ZIP archives are deliberately excluded. CIC-IDS2017's official
download/extract steps are below. For CIC-DDoS2019, import an authorized
`CSV-01-12.zip` as shown in the DDoS setup section to populate the local
catalog and extracted files; the archive is test-only. Never commit benchmark
traffic, local SQLite catalogs, or generated signature lists. The app verifies
pinned model/dataset integrity where configured and rejects missing, altered,
or incompatible artifacts. The dashboard's DDoS and Port Scan shortcuts look
under repository-root `MachineLearningCVE/`; the CLI extraction flow keeps
originals in `testing-data/cic-ids2017/original/`. The **All CIC-IDS2017 files**
option uses the prepared adapted alert CSV. Local analyst state
(`data/reviews.csv`, `data/cases.csv`, and `data/audit.csv`) is ignored and
should be backed up separately if needed.

## CIC-IDS2017 download, setup, and testing

The official download is optional. From `soc-alert-triage/`, run:

```powershell
python cic_ids2017.py download
python cic_ids2017.py extract
python cic_ids2017.py report
```

The original CSVs are kept unchanged in `testing-data/cic-ids2017/original/`;
derived alerts and reports are separate local outputs. The offline `test`
command can train `cic_feature_classifier.joblib` if it is missing, and
`--force` retrains it. **Do not use `test --force` as routine app startup or
release verification.** This pipeline is distinct from the app's frozen
`best_feature_classifier.joblib` default detector.

When intentionally running the offline evaluation, use:

```powershell
python cic_ids2017.py test
```

The dashboard's CIC-IDS2017 shortcuts are **CIC DDoS**, **CIC Port Scan**, and
**All CIC-IDS2017 files**. The all-files option uses the prepared alert CSV.
Tables are limited to 500 displayed rows; the review page is paginated.
Benchmark files are rejected when **Production guardrail** mode is selected.
That guardrail is a demo input check, not a production security boundary.

## CIC-DDoS2019 setup and testing

Official source: <https://www.unb.ca/cic/datasets/ddos-2019.html>. To register
an archive you already have, run from `soc-alert-triage/`:

```powershell
python -m dataset_manager import-archive --source cic-ddos2019 --archive "D:\path\to\CSV-01-12.zip"
python -m dataset_manager validate --dataset DATASET_ID
python -m dataset_manager status
```

Use the dataset ID printed by the importer. Import computes local hashes and
preserves the source archive, extracted originals, and manifest in the ignored
store. Validation may scan tens of millions of label rows and take substantial
time. `CSV-01-12.zip` has test-only roles and no train/validation split; do not
run Dataset Manager training or feature mapping on it.

To score a registered file in the dashboard:

1. Run `streamlit run app.py`.
2. Select **Benchmark testing** → **CIC-DDoS2019 (Development Model)**.
3. Choose **Registered extracted CSV**, select a file, and click
   **Verify and load selected CSV**.

The dashboard checks the selected CSV against the pinned extraction manifest
before inference, scores in chunks, and sends generated alerts through the
usual review/case workflow. `Label` is optional and is never used for scoring.
Alerts accumulate in the existing in-memory dashboard table, so avoid very
large files if the resulting alert set may exceed available memory.

The separately registered external evaluator can score the frozen CIC-IDS2017
baseline without training:

```powershell
python -m dataset_manager evaluate-frozen-external --dataset DATASET_ID
```

It verifies registered dataset/archive/CSV integrity before reading input rows
and writes a report under `dataset_manager_store/evaluations/`. It is a lengthy
streaming evaluation and does not make the CIC-DDoS2019 development result
independent.

## Dataset Manager (optional)

The catalog and experiment artifacts stay isolated in
`dataset_manager_store/`. Available CLI commands include `init`, `discover`,
`validate`, `map`, `train`, `evaluate`, and `status`:

```powershell
python -m dataset_manager init
python -m dataset_manager discover --search-dir testing-data\cic-ids2017\original
python -m dataset_manager validate --dataset cic-ids2017-local
python -m dataset_manager map --dataset cic-ids2017-local
python -m dataset_manager train --dataset cic-ids2017-local --estimators 20 --per-class-limit 2000
python -m dataset_manager status
```

Training requires passing license, schema, label, and quality checks plus
train/validation/test roles. It writes a new experimental artifact and never
replaces the frozen detector. Test evaluation is a separate action. The
CIC-DDoS2019 `CSV-01-12` registration is test-only and does not meet the
training split requirement.

## Alert triage, incidents, and reports

The SOC alert CSV schema requires `alert_id`, `timestamp`, `source`, `username`,
`host`, `source_ip`, `event_type`, `description`, and `severity_hint`.
Supported inputs are this schema, CIC-IDS2017 MachineLearning CSVs, and the
explicit CIC-DDoS2019 experimental route. Unsupported or incompatible schemas
are rejected with an error; invalid timestamps and missing values are retained
and reported rather than silently removed.

Analysts can mark alerts **Not reviewed**, **Needs Review**, **True Positive**,
or **False Positive**, add notes, and set escalation status to **Not escalated**,
**Escalated**, or **Closed**. Cases group selected alerts, an owner, a status,
and a chronological timeline. Case exports are TXT, PDF, and CSV; CIC
evaluation reports can be exported as PDF. Priority scores sort the work queue
but are not an automatic verdict.

## Verification

From `soc-alert-triage/`:

```powershell
python -m pytest -q
python -m compileall -q .
git diff --check
```

The optional browser smoke test is `python ui_smoke_test.py`; install the
Playwright browser once with `python -m playwright install chromium` if it is
not already available. Some unit tests fit tiny temporary models on synthetic
fixtures to exercise training code; they do not train or replace the frozen
release models.

## Reset warning

`python cic_ids2017.py reset` deletes local extracted CIC-IDS2017 files,
reports, and model artifacts; `python cic_ids2017.py reset --all` also deletes
the downloaded archive. These are destructive local-data operations. Back up
needed data and models first; do not use them as troubleshooting commands.
