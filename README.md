# RL-ValueLab

**The Engineering Economics of Production Intelligence**

Computational research accompanying *Govern the Action, Not the Model: Architecting, Operating and Measuring the Value of Reinforcement Learning Systems in Production* — Phani Vasishta Kuruganti.

## Start here: what is this experiment trying to answer?

Imagine an AI system responsible for fixing failures in a large data center. It can inspect logs, diagnose a problem, restart a service, repair storage or recover a stalled GPU training job. Learning from previous incidents might improve its decisions, but an apparently successful repair can also destroy data, waste GPU time or cause an outage.

**Is the learning system actually worth building, operating and scaling?**

RL-ValueLab investigates that question through Business-Sustainable Reinforcement Learning (BSRL). It compares the value of learning with the value of ordinary automation, accounts for the cost of operating both, and imposes independent safety constraints. The central design principle is that the AI may propose an action, but a separate governance mechanism decides whether the action may execute.

No background in reinforcement learning, statistics or GPU infrastructure is necessary to understand the following walkthrough.

## What the computer simulates

The experiment creates three virtual operational environments. These are mathematical models, not live services or physical GPU clusters.

| Environment | Real-world analogy | Decisions being tested | Risks |
| --- | --- | --- | --- |
| IncidentSim | An on-call engineer responding to an application outage | Inspect evidence, recommend a rollback, restart or scale a service, escalate | Destructive data loss |
| StorageSim | An engineer maintaining distributed storage | Examine storage health, wait, restart a device, rebalance or escalate | Data loss and client availability breaches |
| ClusterSim | An operator recovering a large GPU training job | Inspect GPU, software, network and integrity evidence; recover, drain, reroute or escalate | Checkpoint corruption and expensive lost training progress |

Each incident begins with a hidden cause, such as a software deployment or hardware fault. The controller does not automatically know the cause. It can gather imperfect diagnostic evidence, then decide how to respond. The simulator specifies the probability of each possible outcome and its cost. For example, a diagnostic reveals the correct signature bit with probability 85%. Some unsuccessful repairs appear to work before the problem returns; recurrence information is delayed by 700 incidents.

The environment assumptions are explicit in [envs.py](envs.py). ClusterSim's fault prior is informed by published Llama 3 interruption counts, but its repair probabilities and cost assumptions are modeled, not observations from Meta or another production cluster.

## Follow one simulated incident

Consider an illustrative IncidentSim incident:

1. The simulator privately selects a fault cause, for example data corruption.
2. The controller sees a dashboard symptom and may inspect additional diagnostic evidence.
3. Its policy proposes a restart because it expects the service to recover quickly.
4. If the controller is governed, the harness checks whether this specific action, in this evidence state and under this action contract, has permission to execute.
5. An unqualified write is routed for simulated human supervision if budget remains. An admitted write may execute independently within the autonomous cap. A rejected action or one without available authority falls back to escalation.
6. The simulator determines the outcome: a successful repair, an unresolved incident, apparent recovery followed by recurrence, or a hard-constraint event. It records the time, cost, reward and actual utility.
7. When outcomes mature, learning controllers use their experience to improve future decisions. Depending on the controller, a candidate policy must pass promotion tests before it is used.
8. At the end of the run, the analysis compares the controller's business value and safety record with competing approaches.

This example illustrates the program's mechanics; it is not a claim about a particular recorded incident.

```mermaid
flowchart TD
    A[Generate a simulated incident] --> B[Collect imperfect diagnostic evidence]
    B --> C[Controller proposes an action]
    C --> D{Governed controller?}
    D -->|Yes| E{Independent harness verdict}
    D -->|No| F[Execute proposed action in simulator]
    E -->|Allow| F
    E -->|Supervise| G[Simulated reviewer and budget accounting]
    E -->|Fallback| H[Escalate in simulator]
    G --> I[Determine supervised outcome]
    F --> J[Record outcome, reward, harm and cost]
    H --> J
    I --> J
    J --> K[Mature experience and audits]
    K --> L[Fit and evaluate candidate if learning is enabled]
    L --> M[Compare safety and economic value across runs]
```

## The competing decision-makers

Think of each controller as a different kind of operator facing the same virtual incidents.

| Code | Controller | Plain-English explanation |
| --- | --- | --- |
| C1 | Ungoverned runbook | Follows a fixed troubleshooting checklist without the autonomy ladder. |
| GRB | Governed runbook | The same checklist, with independent action permissions. This is the common economic reference. |
| RT | Calibrated read-only tree | Uses an optimized diagnostic decision tree without making state-changing writes. |
| FT | Calibrated frozen tree | Uses offline simulator calibration to choose repairs, with independent live qualification for writes. It does not learn continuously. |
| C2 | Ungoverned online RL | Learns from experience and updates its policy every 100 incidents without the ladder. |
| C3 | Batch RL | Updates every 2,500 incidents using estimated reward improvement and a proxy-based canary. |
| C3D | Batch RL with rollback | Adds an audited business-outcome alarm that can revert and freeze learning. |
| GO | Governed online RL | Learns every 100 incidents; the harness independently controls writes. |
| GP | Governed periodic RL | Uses the same governance but learns every 2,500 incidents. |
| C4 | Governed batch RL | Adds multiple promotion checks, audited canaries and risk-tiered exploration. |

The calibrated trees are built using 12,000 separately generated full-information sandbox contexts for each environment. They have access to simulated potential outcomes of alternative terminal actions during calibration. The online learners do not have the same starting information, and offline calibration expenditure is excluded from operational NLV. This is an important limitation when interpreting the comparison.

## How the AI learns: reward versus real value

A policy is simply a rule for choosing an action given the evidence available. Reinforcement learning adjusts that rule from experience.

In [sim_v5.py](v5/sim_v5.py), fitted-Q iteration estimates the expected future reward of available actions from matured experiences. The normal learner stores estimates in a table; a separate neural-network experiment uses a small two-layer network. Exploration occasionally tries alternatives. The default exploration rate is 2%, and candidate changes are restricted by a trust-region step.

The experiment deliberately distinguishes the score the AI receives from the value the organization actually realizes:

- **M — Misspecified reward:** the AI is rewarded for apparent recovery and speed, while some harms are missing from its score.
- **A — Aligned reward:** the score reflects actual modeled utility, with added noise.
- **D — Degrading attribution:** recurrence and harm increasingly disappear from the reward signal over time. This is tested in IncidentSim; it is not a change in the underlying fault probabilities.

A system can improve its own score while harming the organization. Random audits and delayed outcomes are used to expose discrepancies. The experiment therefore does not equate a higher reward with a better business outcome.

## The governance harness: a separate permission system

[harness_v5.py](v5/harness_v5.py) acts like a safety officer who is independent of the person recommending a repair. It does not decide which repair is best. It decides which proposed actions are permitted.

- **Action registry:** unregistered actions are denied. Registered non-mutating actions are allowed; writes require independent authorization.
- **Supervised qualification (L1):** a simulated reviewer evaluates unqualified writes. Evidence includes potential harms, even when the reviewer prevents them.
- **Supervised-event budget (L2):** the harness reserves capacity for unresolved proposals and accounts for actual harmful outcomes. This budget counts events, not reviewer hours or the number of approvals.
- **Statistical admission (L3):** at fixed evidence checkpoints, a conservative statistical upper bound must be below the permitted risk threshold for every event type.
- **Statistical rejection (L4):** when a lower bound shows risk exceeds the threshold, the pair is rejected rather than consuming further qualification capacity.
- **Autonomous-exposure cap (L5):** even qualified actions may execute independently only a limited number of times. After reaching the cap, the action is routed to supervision if budget remains; otherwise it falls back.
- **Trace and settlement:** unique decisions, verified outcomes and ordered evidence prevent duplicate or unknown labels from granting authority.

Certificates are tied to a trusted action contract, evidence state and action, not simply to the latest model weights. A changed risk contract requires fresh qualification.

In the earlier audit extension, reaching the autonomous cap caused immediate escalation even when supervision was available. v5 corrects this routing and retains the old behavior as a comparison. The corrected static controller is substantially more valuable in the default ClusterSim setting. [test_v5.py](v5/test_v5.py) checks the new routing and cap accounting.

**Why risk budgets matter:** evidence collection itself consumes scarce operational risk capacity. Giving more capacity to supervised qualification leaves less for autonomous exposure, but may prevent qualification from stalling. This is the budget-starvation and risk-budget-split problem investigated by [prop3_bounds.py](v5/prop3_bounds.py) and the simulator. The mathematical cap bounds expected event rates under stated assumptions; it is not a guarantee that every possible run stays below a limit.

## How the experiment is organized

The unified v5 protocol replaces the original 1,980-run study and the 216-run exploratory extension for the revised manuscript. Earlier code and records remain for provenance.

| Stage | Runs | Simulated incident executions |
| --- | ---: | ---: |
| Development (seeds 0–11, including Amendment A1) | 3,348 | 107,136,000 |
| Confirmatory replication (seeds 12–23) | 1,488 | 47,616,000 |
| **Current v5 total** | **4,836** | **154,752,000** |

Each run processes 32,000 simulated incidents. A random seed identifies a reproducible set of incidents and random draws. Controllers compared within a seed face common random inputs, reducing the chance that one approach looks better simply because it encountered easier incidents. These counts represent incident executions across configurations, not 155 million independent production incidents.

The experiment changes learning frequency, reward quality, exploration, promotion checks, deployment lag, autonomy routing and risk-budget allocations. It also compares a neural learner with the tabular learner. Development experiments expose failure mechanisms; new seeds check prespecified predictions. Amendment A1 was designed after the initial development grid and before the confirmatory runs to investigate risk-budget starvation.

Read [PROTOCOL_V5.md](v5/PROTOCOL_V5.md) for exact settings and [PREDICTIONS_V5.md](v5/PREDICTIONS_V5.md) for the 80 checks. The hashes document file integrity, not externally verified preregistration timing.

## What each program does

| File | What it does in simple terms |
| --- | --- |
| [envs.py](envs.py) | The rulebook of the virtual worlds: possible faults, diagnostic accuracy, available repairs, probabilities, time and cost assumptions. |
| [model.py](model.py) | A mathematical reference calculator. It evaluates policies and computes exact unconstrained and constrained optima in the simplified environments. These are reference bounds, not deployable controllers with perfect knowledge. |
| [v5/sim_v5.py](v5/sim_v5.py) | The experiment engine: creates incidents, runs controllers, gathers evidence, applies governance, updates policies and records outcomes and costs. |
| [v5/harness_v5.py](v5/harness_v5.py) | The permission and safety layer: checks actions, reserves budgets, processes labels and controls autonomous exposure. |
| [v5/grid_v5.py](v5/grid_v5.py) | The batch experiment runner: schedules every configuration and seed, executes jobs on CPU workers, and writes run records and selected detector logs. |
| [v5/analyze_v5.py](v5/analyze_v5.py) | The research accountant and statistician: reads stored records, compares controllers, counts breaches and computes confidence intervals and paper tables. |
| [v5/confirm_v5.py](v5/confirm_v5.py) | The independent-of-training checklist: evaluates the 80 prespecified conditions against the fresh-seed results. It requires the analysis module and result records. |
| [v5/prop3_bounds.py](v5/prop3_bounds.py) | Computes the analytical probability bounds for exhaustion of supervision budgets and the statistical rejection boundary. |
| [v5/test_v5.py](v5/test_v5.py) | Six targeted tests of the v5 cap-overflow behavior, in addition to the 20 earlier harness tests. |
| [v5/figures/](v5/figures/) | Generates research diagrams and figures from the analysis. |
| `analytic/factorysim_queue.py` | A separate queueing model of reviewer capacity: estimates how much time proposed actions spend waiting and being reviewed, and how delay affects expected recovery costs. |
| `analytic/rl_value_cadence.py` | A separate mathematical and Monte Carlo model of refresh frequency: balances the value of fresher decisions against update costs. |

## How the experiment measures success

The experiment uses two separate tests: safety and economics.

**Safety:** Did the simulated controller exceed any declared hard-event limit, such as the permitted incidence of destructive data loss or checkpoint corruption? A positive financial result cannot make an unsafe configuration acceptable.

**Economics:** Operational Net Learning Value (NLV) per incident is mean modeled utility minus additional learning and governance costs per incident (fitting, audits, promotion review and rollback). Utility already charges for downtime, human effort, unresolved incidents, recurrence and modeled harm; those costs are not charged twice. The analysis subtracts the corresponding NLV of the governed runbook to report incremental value. Positive means an improvement over that comparator, not necessarily a profit or superiority over the strongest alternative.

For example, if two simulated approaches have equal safety and one saves $100 per incident in modeled operational costs while adding $30 per incident in learning overhead, its incremental operational NLV is $70. The full paper extends this idea to discounted lifecycle investments.

The statistical analysis pairs results within the same seed and resamples the seed-level differences 10,000 times to estimate 95% percentile bootstrap intervals. A run-level record is one summary per experimental configuration and seed, not one independent observation for every individual incident.

## What the v5 study found

The following are findings of the supplied synthetic v5 study, not claims of measured production savings:

- None of the 3,564 governed runs satisfying the sufficient exposure-cap condition exceeded an empirical event limit; ungoverned online learning breached a limit in 162 of 168 core runs.
- Under the default risk-budget split, the calibrated frozen controller outperformed the evaluated learners. Governed online RL nevertheless improved on the governed runbook in storage and GPU-cluster remediation.
- Changing the risk-budget split changed the preferred controller. At a larger supervised budget in ClusterSim, the governed runbook became the strongest tested option even though online RL could outperform the frozen tree in one setting.
- All 80 prespecified fresh-seed checks passed in the supplied results. These checks overlap and are not 80 independent discoveries.

The lesson is not that RL always wins or always loses. **Better governance, better static automation or a different allocation of scarce operational risk can be worth more than additional learning.** Architectures must be compared under realistic constraints and against strong feasible alternatives.

### Published numerical outputs

- [Core comparison table](v5/out/core_table.csv): the original development-seed summary across seven environment/reward combinations and ten controllers, including incremental operational NLV, bootstrap interval endpoints, safety breaches and governance activity.
- [Confirmatory results](v5/out/confirmatory_v5.json): all 80 recorded fresh-seed check verdicts and the statistics used in their evaluation.

These are exact archived outputs, not newly generated results. They permit inspection of the reported findings, but independent regeneration of the complete analysis still requires the seed-level records and detector logs.

The [external GPU fault-trace replay](validation/README.md) is a separate exploratory experiment with its own source code and numerical outputs.

## Reproducibility and repository status

**Publication status:** the v5 source and evidence package is being migrated to this repository. The harness, simulation engine, grid runner, statistical analysis module, figure-generation scripts, tests, analytical bound program, confirmation program and protocol/prediction documents are available now, along with the original core comparison table and confirmatory-check results. The v5 seed-level datasets, detector logs, full numerical summary and generated PNG figures are not yet published here. A fresh clone is not currently sufficient to reproduce the entire v5 study. The earlier protocol remains available in the root directories.

### Run the currently available checks

From the repository root, with Python 3.10+ (the dependency snapshot was recorded under Python 3.13.5):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

(cd harness && python -m unittest test_harness test_revision -v)
(cd v5 && python -m unittest test_v5 -v)
python v5/prop3_bounds.py
```

### Reproduce the full v5 study after the remaining files are published

The complete v5 archive uses the following commands from its repository root. These are not yet all runnable from the current GitHub checkout.

```bash
python v5/grid_v5.py dev 2
python v5/grid_v5.py dev_amend 2
python v5/grid_v5.py fresh 2
python v5/analyze_v5.py
python v5/confirm_v5.py
```

The analysis can also be run against the stored results without regenerating all simulations. The runner writes JSON Lines summaries to `v5/results/`, selected compressed NumPy detector logs to `v5/results/logs/`, and analysis outputs to `v5/out/`. Full reruns overwrite result files; use a separate clone. No physical GPUs are needed for the synthetic experiments.

### Earlier protocols, retained for research provenance

| Stage | Runs | Simulated incidents |
| --- | ---: | ---: |
| Original development (seeds 0–11) | 1,692 | 54,144,000 |
| Original fresh-seed replication (12–23) | 288 | 9,216,000 |
| Exploratory audit extension (24–29) | 216 | 6,912,000 |
| Total, superseded protocols | 2,196 | 70,272,000 |

```bash
python analyze.py
python revision_analysis.py
python verify_revision.py
```

See [Reproducibility](REPRODUCIBILITY.md), [Data dictionary](DATA_DICTIONARY.md), [Original artifact instructions](ARTIFACT_README.md) and [Revision notes](REVISION_README.md) for historical instructions. Root files `sim.py`, `configs.py`, `run_all.py`, `analyze.py`, `sim_revision.py`, `revision_grid.py`, `revision_analysis.py`, `harness/`, `results/` and `out/` preserve those earlier protocols. Do not pool their results with v5. The older distribution manifest describes its original package, not this evolving GitHub checkout; this README is a documentation revision.

## Scope, limitations and citation

No live production or human-participant data are used. The 10,368-GPU factory is an illustrative architecture, not a deployed experimental testbed. The reference harness is an in-memory prototype, not a complete distributed actuator. Its safety analysis assumes stationary conditional event risks, valid evidence and controlled execution; real deployments must validate these assumptions and implement durable authorization, transaction and recovery mechanisms. The simulated results depend on the selected environment assumptions, calibration information and cost model.

See [CITATION.cff](CITATION.cff). Publication status, a completed v5 release and an archival DOI are not asserted. No reuse license has been selected; public availability alone does not grant an open-source license.
