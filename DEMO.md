# CIC-DDoS2019 end-to-end SOC demo

This manual UI demonstration uses the registered CIC-DDoS2019 `UDPLag.csv`
file to exercise scoring, alert review, incident creation, and PDF export.
It was run in an isolated working copy so no existing analyst records were
changed.

> **Benchmark-only warning:** This is testing data, not live production
> traffic. CIC-DDoS2019 is an experimental binary detector. A `DDoS` alert
> means the model predicted `MALICIOUS`; it does not identify an attack
> family or establish that a flow is malicious. These counts are not accuracy
> or independent generalization results.

## Reproduce

1. Use a clean, isolated project copy. Do not copy real-workspace review, case,
   or audit CSVs into it. Keep the benchmark files and local Dataset Manager
   store outside Git.
2. From `soc-alert-triage/`, if the dataset is not already registered, import
   an authorized copy of the official test archive and validate it:

   ```powershell
   python -m dataset_manager import-archive --source cic-ddos2019 --archive "D:\path\to\CSV-01-12.zip"
   python -m dataset_manager validate --dataset DATASET_ID
   python -m dataset_manager status
   ```

   Official source: <https://www.unb.ca/cic/datasets/ddos-2019.html>.
   The archive is test-only; do not train or tune on it. The import preserves
   the original CSVs and registers their hashes. The data is not included in
   this repository.
3. From `soc-alert-triage/`, create and activate a virtual environment,
   install dependencies, and start the dashboard:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

4. In the sidebar choose **Benchmark testing** →
   **CIC-DDoS2019 (Development Model)** → **Registered extracted CSV**.
   Select `01-12/UDPLag.csv`, then click **Verify and load selected CSV**.
   Integrity checks run before scoring.
5. Open **Alert list** and **Review an alert**. Select an alert, set the
   decision to **Needs Review**, enter an analyst note, and click **Save review**.
6. In **Incident cases**, enter a case title and owner, select the reviewed
   alert, and click **Create case**. Open the case and use
   **Download case report (.pdf)**.

## Observed run

The registered `UDPLag.csv` file contained 370,605 processed rows:

| Result | Count |
|---|---:|
| Predicted malicious (generic DDoS alerts) | 366,674 |
| Predicted benign | 3,931 |
| Invalid rows | 0 |

The configured threshold was `0.50`. The first reviewed alert was
`DD19-000000000000` (score `0.999955`); it was marked **Needs Review**, not
confirmed as a true positive. Case `C001` was created as
“UDPLag benchmark alert review” and its PDF was downloaded. No confusion
matrix or accuracy metric was calculated for this UI demonstration.

## Captures

1. Dashboard and selected input

   ![UDPLag dashboard](demo_screenshots/01-dashboard-udplag.png)

2. Generated alerts

   ![Generated alerts](demo_screenshots/02-generated-alerts.png)

3. Reviewed alert and analyst note

   ![Reviewed alert](demo_screenshots/03-reviewed-alert.png)

4. Created incident case and linked alert

   ![Incident case](demo_screenshots/04-incident-case.png)

5. Opened PDF report

   ![Incident PDF report](demo_screenshots/05-opened-incident-pdf.png)

   [Download the generated incident PDF](demo_screenshots/incident-case-report.pdf).
