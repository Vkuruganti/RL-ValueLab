# Audit revision: start here

See **REVISION_README.md** for the repaired reference harness, 216-run extension, corrected census, stronger static comparators, and investment ledger. The instructions below refer to the preserved original study only.

# Govern the Action, Not the Model — computational artifact

Requirements: Python 3.10+, NumPy, SciPy, Matplotlib. Two CPU cores, ~20 minutes for the full grid.

## Reproduce every number in the paper
    python run_all.py dev 2      # development grid: 1,692 runs (seeds 0-11)
    python run_all.py fresh 2    # confirmatory replication: 288 runs (seeds 12-23)
    python analyze.py            # tables, figures and out/numbers.json (all in-text numbers)

`results/` already contains the seed-level records (dev.jsonl, fresh.jsonl) and per-incident logs
for the detector analysis, so `python analyze.py` alone regenerates the tables and figures.

## Files
- envs.py      environment specifications (IncidentSim, StorageSim, ClusterSim); SPEC vs FIXED parameters marked
- model.py     compiled evidence-state MDPs, exact DP, constrained LP, incumbent runbooks
- sim.py       learners (tabular / neural fitted-Q), DR-OPE gates, audited canary, autonomy ladder L1-L4,
               detect-and-rollback, cost ledger
- configs.py   configurations of Table VI
- harness/     reference RL-Ops harness (harness.py) and its tests:  cd harness && python -m unittest -v
- analytic/    approval-queue simulation and policy-refresh model (Sections VIII and IX)
- CONFIRMATORY_PREDICTIONS.md  fresh-seed predictions written before seeds 12-23 were run
- *_HASHES.txt SHA-256 digests recorded at each stage (environments frozen before any learner ran;
               simulator unchanged between development and confirmatory stages)

All environments are synthetic. No production incident data are used or released.
