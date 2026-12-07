# RL-ValueLab

**The Engineering Economics of Production Intelligence**

Computational research accompanying *Govern the Action, Not the Model: Architecting, Operating and Measuring the Value of Reinforcement Learning Systems in Production* — Phani Vasishta Kuruganti.

## Research objective

Business-Sustainable Reinforcement Learning (BSRL) evaluates whether production reinforcement learning delivers incremental business utility after lifecycle learning costs, subject to independent safety constraints. The framework separates learning, policy promotion and action authority.

## Evidence and scope

| Stage | Runs | Simulated incidents |
| --- | ---: | ---: |
| Development (seeds 0–11) | 1,692 | 54,144,000 |
| Fresh-seed replication (12–23) | 288 | 9,216,000 |
| Exploratory audit extension (24–29) | 216 | 6,912,000 |
| Total | 2,196 | 70,272,000 |

IncidentSim, StorageSim and ClusterSim are synthetic evidence-state decision environments. The audit extension compares governed runbooks, calibrated static controllers and online and periodic RL. Separate analytical experiments model approval queues and policy refresh economics. No live production or human-participant data are used. The 10,368-GPU factory is an illustrative architecture, not a deployed testbed.

## Quick start

From the repository root, with Python 3.10+ (the dependency snapshot in requirements.txt was recorded under Python 3.13.5):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python revision_analysis.py
(cd harness && python -m unittest test_harness test_revision -v)
python verify_revision.py
```

See [Reproducibility](REPRODUCIBILITY.md), [Data dictionary](DATA_DICTIONARY.md), [Original artifact instructions](ARTIFACT_README.md) and [Revision notes](REVISION_README.md). Full reruns overwrite result files; use a separate clone. Check the distribution manifest before running any programs.

## Repository layout

- `envs.py`, `model.py`: synthetic environments and exact solvers.
- `sim.py`, `configs.py`, `run_all.py`, `analyze.py`: original study.
- `sim_revision.py`, `revision_grid.py`, `revision_analysis.py`: exploratory extension.
- `harness/`: repaired reference implementation and tests; legacy implementation retained solely for provenance.
- `results/`: seed-level records and selected per-incident logs.
- `out/`: numerical summaries, comparisons and figures.
- `analytic/`: approval queue and refresh economics models.
- `CONFIRMATORY_PREDICTIONS.md`, `*_HASHES.txt`: recorded research provenance.

## Interpretation

The original and revised protocols differ. The original experiments use local risk allocations; the extension includes a finite-registry global allocation and exposure cap. These two changes are evaluated jointly. The reference harness is an in-memory research prototype, not a distributed production actuator. The legacy harness has known defects. Positive net learning value does not establish safety. The 216-run extension is exploratory, not part of the original confirmatory predictions. Hashes establish content integrity, not independently verified registration timing.

## Citation and reuse

See [CITATION.cff](CITATION.cff). Publication status and an archival DOI are not asserted. No reuse license has been selected; public availability alone does not grant an open-source license.
