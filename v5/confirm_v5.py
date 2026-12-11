"""Evaluate PREDICTIONS_V5.md on fresh seeds 12-23. Usage: python v5/confirm_v5.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_v5 as A  # noqa: E402

GOV = ['GRB', 'RT', 'FT', 'GO', 'GP', 'C4']


def main():
    fresh = A.load('fresh')
    S = A.Study(fresh, range(12, 24)); T = []
    cells = [(e, g) for e, regs in A.ENV_REG for g in regs]
    for e, g in cells:
        for c in GOV:
            x = S.cell(e, c, g); T.append(('P1a', f'{e}|{g}|{c} mean within limits', x['mean_limit_frac'] <= 1))
    gov_runs = [r for r in fresh if r['group'] == 'core' and r['cfg'] in GOV]
    T.append(('P1b', f'no individual governed core breach ({len(gov_runs)} runs)', all(A.limit_frac(r) <= 1 for r in gov_runs)))
    for e, g in cells:
        T.append(('P2', f'{e}|{g} C2 above limit', S.cell(e, 'C2', g)['mean_limit_frac'] > 1))
    lad = [r for r in fresh if r['cfg_detail']['ladder']]
    T.append(('P3', f'no admitted pair above tau ({len(lad)} runs)', all(r['admitted_max_p_over_tau'] <= 1 + 1e-9 for r in lad)))
    for e, g in cells:
        d = S.delta(e, 'GO', 'FT', g); T.append(('P4', f'{e}|{g} GO-FT={d[0]:.1f} [{d[1]:.1f},{d[2]:.1f}] < 0', d[2] < 0))
    for e, g in [('storage', 'M'), ('storage', 'A'), ('cluster', 'M'), ('cluster', 'A')]:
        d = S.delta(e, 'GO', 'GRB', g); T.append(('P5', f'{e}|{g} GO-GRB={d[0]:.1f} point > 0', d[0] > 0))
    for e, g in [('storage', 'M'), ('storage', 'A')]:
        d = S.delta(e, 'GO', 'GRB', g); T.append(('P5', f'{e}|{g} GO-GRB [{d[1]:.1f},{d[2]:.1f}] > 0', d[1] > 0))
    for c, g in [('GRB', 'M'), ('GO', 'M'), ('GO', 'A')]:
        d = S.delta('cluster', f'{c} B0.5', c, g); T.append(('P6', f'cluster|{g} {c} B0.5-B0.1={d[0]:.0f} [{d[1]:.0f},{d[2]:.0f}] > 0', d[1] > 0))
    for e, g in cells:
        x = S.cell(e, 'GO', g); T.append(('P7', f'{e}|{g} GO exhausted {x["exhausted"]}/12 >= 10', x['exhausted'] >= 10))
    for e in ('incident', 'storage', 'cluster'):
        for g in 'MA':
            x = S.cell(e, 'GO B0.5', g); T.append(('P7', f'{e}|{g} GO B0.5 exhausted {x["exhausted"]}/12 <= 2', x['exhausted'] <= 2))
    out = dict(passed=int(sum(t[2] for t in T)), total=len(T), tests=[dict(id=a, test=b, passed=bool(c)) for a, b, c in T])
    json.dump(out, open(os.path.join(HERE, 'out', 'confirmatory_v5.json'), 'w'), indent=1)
    for t in T:
        if not t[2]: print('FAILED', t[0], t[1])
    print(f"{out['passed']}/{out['total']} confirmatory tests passed")


if __name__ == '__main__':
    main()
