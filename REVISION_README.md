# Audit revision — BSRL

The original 1,980-run grid and original frozen simulator are retained unchanged. This revision adds 216 exploratory runs (6 seeds, 24–29, per environment × regime × configuration). These are not part of the original 31 prespecified predictions. Original `harness.py` is preserved as `harness/legacy_harness.py` for provenance, but it has known accounting and label integrity defects and must not be used for deployment.

## Commands (run from BSRL_artifact)

```
cd harness && python -m unittest test_harness test_revision -v && cd ..
python revision_grid.py         # 216 new runs, writes results/revision.jsonl
python revision_analysis.py     # original census, paired NLV contrasts, economic scenario CSV and JSON
python verify_revision.py       # 3 legacy and 3 revision exact replays
python analyze.py               # original analysis and original numbers.json (not revised tables)
```

New grid uses `sim_revision.py`, with the same environments and FQI code, and routes terminal proposals through the repaired `harness/harness.py`. Diagnostic read steps remain in the simulator. The original `sim.py` remains frozen. The new risk protocol uses a single finite action-contract registry, alpha_global=0.0002, uniform allocation across state-action-event triples, and a conservative horizon-wide autonomous authorization cap calculated using the unconditional expectation bound; local comparison uses original 0.05 per pair/event without the cap. This contrast changes allocation and cap jointly, not independently. All new online variants use epsilon=.02 and L4. Runtime evidence is retained across policy-only changes within the invariant action contract. Unknown counterfactual outcomes are bounded conservatively for admission and rejection; unknown realized outcomes leave the budget reservation outstanding. This is an in-memory reference prototype, not a crash-recoverable or externally authenticated distributed actuator. A privileged execution gateway must verify leases, identity, scope, and once-only execution independently.

Calibrated read-only and frozen model-based diagnostic trees use independent synthetic full-information sandbox calibration (12,000 simulated fault contexts per environment, one potential outcome per terminal action); no online updates. This is a stronger baseline but requires a validated simulator or equivalent historical data in real deployments. The cost of obtaining the calibration dataset and initial development is not included in short-run operational NLV. The 3-year investment case explicitly assumes rather than measures deployment costs and minutes saved. No live system or human-participant data are used.

Outputs: `out/revision_numbers.json`, `out/revision_results.csv`, `out/investment_cases.csv`. The original `out/numbers.json` is the legacy analysis; don't confuse it with the revision. The new manuscript and supplement explain the distinction.
