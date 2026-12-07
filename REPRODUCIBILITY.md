# Reproducibility

Run commands from the repository root. Verify the original package before running programs that regenerate outputs:

```bash
# macOS
shasum -a 256 -c MANIFEST.sha256
# Linux
# sha256sum -c MANIFEST.sha256
```

The manifest covers this prepared distribution, not an independently timestamped preregistration. Historical hash files are preserved as supplied. The original development-stage runner hash differs from the current runner; its current hash matches the fresh-stage hash. All entries in REVISION_HASHES.txt matched at packaging time.

## Reanalyze stored data

```bash
python analyze.py
python revision_analysis.py
```

Expected record counts: 1,692 development, 288 fresh, 216 revision. Each run has 32,000 incidents. The legacy and revised analysis write separate numerical summaries.

## Tests and selected replays

```bash
(cd harness && python -m unittest test_harness test_revision -v)
python verify_revision.py
```

The supplied logs record 20 passing tests and six exact selected replays (three legacy, three revised). A full independent rerun of all experiments is not claimed.

## Regenerate all runs

```bash
python run_all.py dev 2
python run_all.py fresh 2
python revision_grid.py
python analyze.py
python revision_analysis.py
```

These commands overwrite stored result files. Use a separate clone. Parallel output ordering can differ; compare records by experiment identifiers rather than line order. Runtime depends on CPU and dependency versions.

## Separate analytical models

```bash
python analytic/factorysim_queue.py
python analytic/rl_value_cadence.py
```

These are not RL training runs. Their results are conditional on the modeled assumptions.
