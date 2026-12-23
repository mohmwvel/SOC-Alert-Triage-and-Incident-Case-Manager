# Data Dictionary: alerts.csv

All records are made up. IP addresses are private (10.x.x.x) or from the
documentation ranges 198.51.100.x and 203.0.113.x. No real people or systems.

| Column | What it means | Example | Can it be blank? |
|---|---|---|---|
| alert_id | Unique ID for the alert | A001 | No |
| timestamp | When the alert happened (YYYY-MM-DD HH:MM:SS) | 2026-12-01 08:14:22 | Yes. Blank values are flagged |
| source | The security tool that raised the alert | EDR, IDS, Firewall, AuthServer | No |
| username | The account involved. "unknown" if not known | user_amira | No |
| host | The computer or device involved | WS-FIN-01 | Yes. Blank values are flagged |
| source_ip | The IP address the activity came from | 10.10.1.23 | No |
| event_type | Kind of activity | Login, Process, FileAccess, Connection, Signature, Block, Allow | No |
| description | Short plain-language summary of what was seen | Failed login for an unknown username | No |
| severity_hint | How serious the tool thinks it is: low, medium or high | high | No |

## Columns the app adds (not in the file)

| Column | What it means |
|---|---|
| time | The timestamp as a date and time. Empty if the timestamp is missing or unreadable |
| problem | A note about a data problem, such as "No timestamp" or "No host name". Empty if there is no problem |
| decision | The analyst's saved decision, or "Not reviewed" |
| note | The analyst's saved note |
| priority_score | A work-order score from 0 to 100. It is based on severity, data problems and review state |
| priority | High, Medium or Low. It is a label made from `priority_score` |

## CIC-IDS2017 alert columns

| Column | What it means |
|---|---|
| destination_port | CIC destination port used as the visible flow identifier |
| cic_original_label | Original benchmark label; not used for inference |
| cic_source_file | Original CIC capture CSV containing the flow |
| feature_explanation | Three important model features for the predicted flow |
| mitre_technique_id | Suggested MITRE ATT&CK technique ID |
| mitre_technique_name | Suggested MITRE ATT&CK technique name |
| escalation_status | Not escalated, Escalated or Closed |

## Sample file

20 alerts. Severity hints: 7 low, 7 medium, 6 high.
Two alerts have data problems on purpose, so the checks can be tested:
- A019: no host name
- A020: no timestamp
