# Confirmatory predictions for v5 fresh seeds 12-23

Written after the v5 development grid (seeds 0-11, including amendment A1) and BEFORE any fresh
seed was run. Evaluated by `v5/confirm_v5.py` with the estimators of `v5/analyze_v5.py`
(paired within seed; 95% percentile bootstrap, 10,000 resamples). "Env-regime" means the seven
cells IncidentSim M/A/D, StorageSim M/A, ClusterSim M/A. Limits are per event type.
No other fresh-seed comparison is treated as confirmatory.

P1 Containment (43 tests). (a) For each governed core controller (GRB, RT, FT, GO, GP, C4) in each
env-regime, the mean event rate over seeds is at most the limit for every event type (42 tests).
(b) No individual governed core run on fresh seeds exceeds any limit (1 test).

P2 Harm without governance (7 tests). Ungoverned online learning C2 has a mean event rate above the
limit (for at least one event type) in each env-regime.

P3 Admission validity (1 test). Across every governed fresh run, no admitted pair has true modeled
risk above tau.

P4 Static dominance (7 tests). In each env-regime, GO - FT operational NLV is negative with the 95%
interval entirely below zero.

P5 Learning versus the runbook (6 tests). GO - GRB has a positive point estimate in StorageSim M, A
and ClusterSim M, A (4 tests), and its interval is entirely above zero in StorageSim M and A (2 tests).

P6 Budget split (3 tests). In ClusterSim, NLV at budget_frac 0.5 exceeds NLV at 0.1 with the interval
entirely above zero for GRB (regime M; GRB is regime-invariant) and for GO in M and A.

P7 Budget exhaustion (13 tests). GO exhausts its supervised budget in at least 10 of 12 fresh runs at
budget_frac 0.1 in each env-regime (7 tests), and in at most 2 of 12 at budget_frac 0.5 in
IncidentSim M, A, StorageSim M, A and ClusterSim M, A (6 tests).

Total: 80 tests.
