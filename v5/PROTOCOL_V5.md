# Unified protocol v5 (fixed before any v5 run)

Supersedes the two earlier protocols (original 1,980-run grid; 216-run audit extension) for every
result reported in the revised manuscript. Legacy code, records and hashes are retained unchanged.

## What changed relative to earlier protocols, and why

1. **One harness for every controller.** All terminal proposals pass `v5/harness_v5.py`.
2. **Cap-overflow routing (harness defect fix, diagnosed post hoc).** In the audit extension an
   admitted pair that met the autonomous-exposure cap was routed to FALLBACK (escalation). That
   removed human-approved execution even when the supervised budget was available, and it decided
   the ClusterSim ranking of learning against the frozen tree. v5 demotes such proposals to
   SUPERVISE with an L2 reservation. Supervised harm stays bounded by B_e and autonomous writes by
   M, so Theorem 2 is unchanged. The legacy routing is rerun as a sensitivity arm ("authority" group).
3. **Strict risk allocation everywhere.** alpha_global = 0.0002 across the finite registry of
   (contract, state, write, event) keys; autonomous cap M from Theorem 2; tau_e = 5 d_e;
   B_e = floor(0.1 d_e N); reviewer catch v = 0.9; checkpoints 30 * 2^(l-1), l <= 8.
4. **L4 enabled on every ladder configuration** (it is part of the framework); its removal is an ablation.
5. **Exploration eps = 0.02 for every learner** (uniform for online, tiered for C4-family batch).
   eps in {0.05, 0.10} is a sensitivity group.
6. **Frozen tree screens writes at the configured tau** (previously hard-coded at 5d).

## Fixed design

- 32,000 incidents per run. Development seeds 0-11. Confirmatory seeds 12-23, run only after
  `PREDICTIONS_V5.md` is written and hashed.
- Baseline for every economic comparison: the governed runbook GRB (C1 behind the ladder). In
  IncidentSim and StorageSim the C1 runbook issues no writes, so GRB and C1 coincide.
- Paired differences within seed; 95% percentile bootstrap over seeds, 10,000 resamples,
  generator seed 20261210.
- Operational NLV per incident = mean utility - (fit + audit + review + rollback cost) / N.

## Controllers (core group: every environment and regime)

| Code | Description |
|---|---|
| C1 | static runbook, no harness |
| GRB | runbook behind the ladder |
| RT | calibrated read-only diagnostic tree, behind the ladder |
| FT | calibrated frozen model-based tree, writes screened at tau, behind the ladder |
| C2 | ungoverned online FQI (update every 100) |
| C3 | batch FQI every 2,500, DR-OPE value gate, proxy canary, no harness |
| C3D | C3 + audited business-outcome alarm with rollback and freeze |
| GO | online FQI behind the ladder (update every 100) |
| GP | online FQI behind the ladder, update every 2,500 |
| C4 | governed batch: LCB value gate, business gate, integrity gate, ladder-aware constraint gate, audited canary, tiered exploration, 10% audits |

Regimes: IncidentSim M, A, D; StorageSim M, A; ClusterSim M, A.

## Mechanism groups (development seeds only)

- detect: C1 and C2, IncidentSim M and D, with logs and exact-value traces (Table VII detectors,
  thresholds unchanged: z = 4, TV 0.15, rank drop 0.3, burn multiple 2).
- ablate: C4 without ladder (A1), without integrity gate (A2), point value gate (A3), without
  business gate (A5), uniform exploration (C4-U), without audits (C4-noaudit), without L4; IncidentSim M, A, D.
- l4: GO without L4, every environment and regime.
- lag: C2 and GO with deployment lag 5-25 update intervals; IncidentSim M, A.
- rate: C3-style audited alarm on online FQI (C2D) at update intervals 2,500-100 and GO at
  2,500-250; IncidentSim M.
- eps: C2 and GO at eps 0.05 and 0.10; IncidentSim and ClusterSim, M and A.
- neural: C2, GO and C4 with the two-layer network learner; IncidentSim M, A.
- authority: GRB, FT and GO under (i) legacy cap-overflow fallback, (ii) tau = 2d, (iii) tau = d,
  (iv) no autonomous cap (diagnostic; outside Theorem 2's sufficient condition); every environment, M and A.

## Amendment A1 (added after the development grid, before any confirmatory seed)

Development results showed the supervised budget B_e = floor(0.1 d_e N) exhausted in most governed
learning runs, including runs whose only supervised pairs were safe. Because Theorem 2's cap is
M = floor(N(d_e - B_e/N - alpha)/tau_e), B and M share one incident-level limit. Amendment A1 adds a
`budget` group that varies budget_frac in {0.05, 0.25, 0.5} (0.1 is the primary) for GRB, FT and GO in
every environment, regimes M and A. It runs on development seeds (stage dev_amend) and on the
confirmatory seeds together with the core group. `budget_frac` is a new Cfg field whose default
reproduces every earlier v5 record exactly (regression checked on three runs).

## Packaging note (after all runs)

Detector-log filenames now use underscores instead of spaces (`grid_v5.py`, `analyze_v5.py`). No simulation logic or analysis changed; `analyze_v5.py` and `confirm_v5.py` regenerate identical outputs. Current digests are in `MANIFEST.sha256`; the digests in PROTOCOL_HASHES.txt and PREDICTION_HASHES.txt record the files as they were at those times.
