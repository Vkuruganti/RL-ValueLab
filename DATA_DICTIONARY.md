# Data dictionary

`results/dev.jsonl`, `results/fresh.jsonl`, and `results/revision.jsonl` store one JSON object per simulation run. The first two preserve the original protocol. The last contains the exploratory audit extension.

| Field | Meaning |
| --- | --- |
| env | Synthetic environment: incident, storage, cluster |
| cfg | Controller or learner configuration |
| regime | Reward regime (M misspecified, A aligned, D progressive attribution loss) |
| seed | Random seed identifier |
| N | Incident count |
| meanU | Mean realized business utility, USD/incident |
| C_L | Additional learning costs, USD/run |
| ev_rate | Event-rate vector, proportions rather than percentages |
| ev_count | Event-count vector |
| n_audit | Number of audited outcomes |
| v_final | Exact value of final policy, USD/incident |
| admitted_pairs, rejected_pairs | Counts of qualified and rejected evidence-state/action pairs |
| admitted_max_p_over_tau | Maximum admitted modeled risk divided by qualification threshold |
| sup_events | Supervised realized event-count vector |
| mean_minutes | Mean incident duration, minutes |
| trace | Recorded policy evaluation history |
| fits, reviews, rollbacks, promotions, canaries | Counts of corresponding operations |
| supervised, blocked, converted, rejected_routes | Counts of supervision, blocking and fallback routing |
| alarms, gate_value, gate_business, gate_integrity, gate_constraint, canary_fail | Detector and gate counters |
| pairs | Pair-level qualification records |
| group, cfg_detail | Original experiment group and configuration details |
| auto_writes, auto_cap | Revised autonomous writes and authorization cap (null if uncapped) |
| exposure_routes | Revised count of exposure-cap fallback routes |
| alpha_pair | Revised statistical allocation per pair/event |
| baseline, strict | Revised baseline mode and strict-protocol flag |

Event vectors follow the environment definition in `envs.py` and `model.py`; consult the event definitions before selecting a column. Operational value is `meanU - C_L/N`. Incremental NLV is the difference in operational value from the matched comparator. This is not full discounted lifecycle NLV.

`out/revision_results.csv` contains paired contrasts with the governed runbook, read-only tree and frozen tree; `low` and `high` are bootstrap limits for the runbook contrast. `rate` is a vector of mean event proportions. `breaches` counts individual runs above an applicable limit. `out/investment_cases.csv` contains hypothetical three-year investment scenarios, not observed revenue. `results/logs/*.npz` contains selected incident-level monitoring traces; consult the simulator and analysis for array semantics.
