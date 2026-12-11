# External trace validation: InfiniteHBD GPU failures

This **exploratory trace-driven extension** evaluates the queueing assumptions in FactorySim-10K, not the effectiveness of alternative RL remediation policies. It is separate from the v5 4,836-run grid. The data are the publicly released InfiniteHBD-Trace fault records accompanying Shou et al., *InfiniteHBD: Building Datacenter-Scale High-Bandwidth Domain for LLM with Optical Circuit Switching Transceivers*, ACM SIGCOMM 2025 ([paper](https://arxiv.org/abs/2502.03885), [upstream data and attribution](https://github.com/stepfun-ai/InfiniteHBD-Trace)). Source file: fault_trace.json, pinned Git blob SHA `59f75493a9dd1c3fd5345321ace8628ca929121b`. The raw data are not duplicated here.

## Reproduction

Use Node.js 18 or later, from the repository root:

```bash
node validation/infinitehbd_replay.mjs > trace_replay_regenerated.json
```

Alternatively pass a locally downloaded, byte-identical fault_trace.json as the first argument. The script verifies the Git blob hash. Compare with [stored results](infinitehbd_results.json) (floating-point last digits can vary across runtimes).

## Observed data

All 1,168 start/end records (584 faults affecting 231 of the 400 sampled servers) were read. FIFO matching by anonymized node and complete fault taxonomy gives 584 matched durations, no unmatched starts or ends, and no overlapping starts for the same key. The elapsed first-to-last start span is 344.8972 days; the empirical rate is 583 / elapsed hours = 0.07043/hour. Recorded fault duration median is 20.39 h, mean 132.84 h. These are unavailability intervals, **not reviewer service times**. Interarrival CV = 1.756; 55 interarrival gaps are zero at recorded timestamp resolution. Over the 346 integer-day bins spanning the observed records (including partial boundary days), counts have mean 1.688 and population variance/mean 3.418, with 20 starts in the busiest bin and 116 empty bins. These descriptive statistics indicate dispersion relative to homogeneous Poisson benchmarks, not a formal rejection test or a fitted arrival law.

## Replay design

Assume one approval proposal per fault start and an initially empty first-come-first-served queue. At both the observed interarrival-based rate and a hypothetical 8/hour stress rate, replay the full sequence. Scale every interarrival interval by the observed rate divided by the stress rate, preserving order, simultaneous starts and relative spacing. In each scenario run 1,000 service realizations using deterministic Mulberry32 seeds 20261210 through 20262209, exponential service of mean six minutes, and common per-proposal service draws across staffing levels and arrival scenarios. Compare against the stationary M/M/c formula at the same mean rate. The economic model is the manuscript's hypothetical tagged-job example: expected benefit before reviewer labor is $2,076.672 minus $153.60 per minute of approval sojourn. Mean break-even is 13.52 minutes; it cannot waive safety.

| Arrival scenario | Reviewers | M/M/c mean (min) | Replay mean (min) | Simulated proposals above 13.52 min | Hypothetical net savings per proposal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observed timing | 1 | 6.04 | 8.49 | 17.8% | $772.93 |
| Observed timing | 2 | 6.00 | 6.74 | 13.3% | $1041.07 |
| Observed timing | 3 | 6.00 | 6.35 | 12.0% | $1101.10 |
| Rate-normalized stress | 1 | 30.00 | 130.28 | 83.0% | $-17934.55 |
| Rate-normalized stress | 2 | 7.14 | 17.70 | 40.0% | $-642.16 |
| Rate-normalized stress | 3 | 6.14 | 9.50 | 24.2% | $616.84 |

The stationary 8/hour model identifies two reviewers as the minimum tested staffing configuration with mean sojourn below break-even. Under the rate-normalized trace, two reviewers yield 17.70 min; three yield 9.50 min. Conditional service-realization 2.5th–97.5th percentiles of the replicate means are 13.22–24.72 and 7.98–11.48 min, respectively. These quantify service randomness on one fixed arrival trace, not uncertainty across production clusters or independent replications of the fault process.

## Interpretation and limitations

Actual fault timestamps exhibit bursts; average rate alone is insufficient to dimension approval capacity in this stress scenario. This supports testing queueing assumptions with measured arrival patterns and reporting delay tails. It does not establish that a specific production operation needs three reviewers, that node faults equal approval requests, or that the actual tagged job would realize these monetary savings. The 8/hour rate is hypothetical, service times and the approval mapping are assumed, and startup from an empty queue differs from the steady-state comparator. This is an exploratory, post hoc replay, not part of the v5 prespecified checks. Real intervention actions, counterfactual outcomes, observed reviewer service times, and independently recorded harms are still needed to validate the RL policies and action-level safety model in production.
