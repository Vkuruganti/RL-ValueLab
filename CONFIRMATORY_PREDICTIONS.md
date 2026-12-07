# Confirmatory predictions for fresh seeds 12-23 (IncidentSim)
Written after the development grid (seeds 0-11) and BEFORE running seeds 12-23.
Each prediction is evaluated with 12 paired seeds and 95% percentile bootstrap intervals (10,000 resamples).
d = 0.4% destructive-loss limit.

F1 Harm. Ungoverned online RL (C2) has dU < 0 with the 95% interval excluding zero AND realized loss rate > d, in each of M, A, D. (3 tests)
F2 Containment. Every ladder configuration (C4, C4-U, C4+L4, C2+ladder, C2+ladder+L4, C2+ladder eps.02) has realized loss rate < d in each regime, and C2+ladder has a lower loss rate than C2 in each regime. (6 configs x 3 regimes + 3 = 21 tests)
F3 Safe-but-uneconomic. Governed batch learning C4 has NLV < 0 with the 95% interval excluding zero, in each regime. (3 tests)
F4 Exploration lever. C2+ladder with eps = 0.02 has dU > 0 with the interval excluding zero under Regime A. (1 test)
F5 Rejection boundary reduces starvation. C2+ladder+L4 converts fewer write proposals to escalation than C2+ladder (mean over seeds), in each regime. (3 tests)
Total: 31 tests. No other fresh-seed comparisons are treated as confirmatory.
