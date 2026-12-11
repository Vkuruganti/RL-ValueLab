"""Exact evaluation of Proposition 3 (budget starvation and the rejection boundary) for IncidentSim.
Usage: python v5/prop3_bounds.py"""
import math
from scipy.stats import beta, binom

L = 8; CHECKS = [30 * 2 ** i for i in range(L)]
d = 0.004; tau = 5 * d; N = 32000; B = math.floor(0.1 * d * N); v = 0.9
a = 0.0002 / 81          # strict allocation: alpha_global over 81 (contract, state, write, event) keys
p = 0.109                 # restart in the state with a positive dashboard and no recent deploy


def cp_lower(x, n, lvl):
    return 0.0 if x <= 0 else beta.ppf(lvl, x, n - x + 1)


def k_not_rejected(n, lvl, t):
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cp_lower(mid, n, lvl) <= t: lo = mid
        else: hi = mid - 1
    return lo


if __name__ == '__main__':
    print(f'B={B}, alpha_we={a:.3g}, tau={tau}')
    for n in CHECKS:
        k = k_not_rejected(n, a / L, tau)
        p_not = binom.cdf(k, n, p); p_y = binom.sf(B - 1, n, (1 - v) * p)
        print(f'n={n:5d}  k={k:4d}  P(not rejected by n) <= {p_not:.3g}  P(escaped >= B within n) = {p_y:.3g}  bound = {min(1, p_not + p_y):.3g}')
    x = math.log(L / a) / math.log(1 / (1 - tau)); n0 = min(c for c in CHECKS if c >= x)
    print(f'safe-pair zero-event threshold {x:.1f} -> checkpoint {n0}')
    for r in (0.5, 1, 2):
        print(f'without L4, {r} restart proposals per safe label: P(exhaustion before n0) >= {binom.sf(B - 1, int(r * n0), (1 - v) * p):.3g}')
