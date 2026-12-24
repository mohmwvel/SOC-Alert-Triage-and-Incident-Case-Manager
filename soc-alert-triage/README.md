# SOC Alert Triage and Incident Case Manager

This folder contains the Streamlit application, detector and data services,
Dataset Manager, and tests for a local academic SOC workflow demonstration.
It is not a live SOC/SIEM integration. For full architecture, measured
limitations, artifact requirements, and dataset provenance, see the
[repository release guide](../README.md) and [architecture](ARCHITECTURE.md).
The [end-to-end demo](../DEMO.md) includes run instructions and screenshots
for CIC-DDoS2019 scoring, alert review, case creation, and PDF export.

## Install and run

Use Python 3.10 or later. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.
Pinned model bundles and their feature contracts are versioned in this
repository. Benchmark CSVs, archives, the local Dataset Manager SQLite
catalog, and analyst state are not included. The app does not download data or
models automatically.

## Models and benchmark profiles

- **CIC-IDS2017 default:** frozen ExtraTrees-80 model, 78 ordered numeric
  features, output classes `BENIGN` and `Brute Force`. It is not a detector for
  all CIC-IDS2017 attack families; in particular, it does not have a DDoS
  output class. Raw MachineLearning CSVs may lack timestamps and IP metadata.
- **CIC-DDoS2019:** opt-in experimental HistGradientBoosting binary model.
  It outputs generic BENIGN/MALICIOUS predictions, not attack-family labels.
  Its development/validation data reused a previously evaluated test-only
  partition, so its score is not independent generalization evidence.
- **Other CIC-IDS2017 experimental detectors:** optional and disabled by
  default; they do not replace the frozen default detector.

The CIC-DDoS2019 `CSV-01-12` archive is test-only. Do not assign its files to
train/validation, build a training feature map from them, or train on them.
For registered sources, select **Benchmark testing** →
**CIC-DDoS2019 (Development Model)** → **Registered extracted CSV**, select a
file, then click **Verify and load selected CSV**. Smaller compatible files can
use **Upload a CSV**. The app verifies the registered file before inference,
scores in chunks, and routes alerts to the shared review and case workflow.

The binary model's `Label` column is optional and is never used for scoring.
Its `DDoS` SOC event type means only that the model predicted MALICIOUS; it is
not attack-family classification. Large scored alert sets are retained in
memory by the existing dashboard.

## CIC-IDS2017 data and reports

Official dataset: <https://www.unb.ca/cic/datasets/ids-2017.html>. From this
folder, the optional official download/extract flow is:

```powershell
python cic_ids2017.py download
python cic_ids2017.py extract
python cic_ids2017.py report
```

To run the separate offline CIC-IDS2017 adaptation/evaluation pipeline:

```powershell
python cic_ids2017.py test
```

This command may train the separate `cic_feature_classifier.joblib` artifact
if it is missing. `python cic_ids2017.py test --force` retrains that artifact
and rewrites local reports; neither command is routine dashboard startup or
final verification. This offline model/report is separate from the app's
frozen ExtraTrees-80 default. See the release guide for the reported test
metrics and the distinction between those model paths.

## Dataset Manager

The manager keeps its SQLite catalog, imported data, and experiment outputs in
the ignored `dataset_manager_store/` directory. For example:

```powershell
python -m dataset_manager init
python -m dataset_manager discover --search-dir testing-data\cic-ids2017\original
python -m dataset_manager validate --dataset cic-ids2017-local
python -m dataset_manager map --dataset cic-ids2017-local
python -m dataset_manager status
```

Experimental training is optional and requires passing license, schema,
label, and quality checks plus valid split roles:

```powershell
python -m dataset_manager train --dataset cic-ids2017-local --estimators 20 --per-class-limit 2000
python -m dataset_manager evaluate --experiment EXPERIMENT_ID
```

Training writes an isolated experiment and never installs or replaces the
frozen detector. `CSV-01-12` CIC-DDoS2019 contains only the test split and
cannot be used for Dataset Manager training. The explicit external evaluator
is a separate read-only workflow:

```powershell
python -m dataset_manager evaluate-frozen-external --dataset cic-ddos2019-d5224f73b59f2be7
```

It verifies registered dataset integrity before reading CSV rows and writes a
local report. It does not retrain the frozen model.

## Alert handling and tests

The dashboard supports SOC alert CSVs and the selected benchmark routes.
Analysts can record True Positive/False Positive/Needs Review decisions, notes,
and escalation status; create and update incident cases; inspect timelines;
and export case TXT/PDF/CSV reports. Review, case, and audit state is local and
ignored by Git. Benchmark data is not production traffic.

Run the complete test suite:

```powershell
python -m pytest -q
python -m compileall -q .
git diff --check
```

The optional Playwright browser smoke test is `python ui_smoke_test.py`; if
needed, install its browser with `python -m playwright install chromium`.

## Local artifacts and reset warning

The CIC-IDS2017 dashboard model, offline model, CIC experiment models,
feature contracts, JSON manifests, and reports are included and hash-checked
where configured. CIC-IDS2017 and CIC-DDoS2019 raw CSVs/archives and the
Dataset Manager SQLite catalog are excluded. The DDoS model bundle and
validation metrics are included, but registered CSV scoring requires importing
an authorized archive locally with the Dataset Manager instructions above.

`python cic_ids2017.py reset` deletes local CIC-IDS2017 extracted data,
reports, and model artifacts; `--all` also deletes its downloaded archive.
Back up needed files before using reset.
