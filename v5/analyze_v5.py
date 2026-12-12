"""Build every number used in the revised manuscript from v5/results/*.jsonl.

Usage (repository root):  python v5/analyze_v5.py
Writes v5/out/numbers_v5.json and v5/out/core_table.csv.
"""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from sim_v5 import compiled, RECUR_DELAY  # noqa: E402
from model import summary  # noqa: E402

OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
SEED = 20261210
ENV_REG = [('incident', 'MAD'), ('storage', 'MA'), ('cluster', 'MA')]
CORE = ['C1', 'GRB', 'RT', 'FT', 'C2', 'C3', 'C3D', 'GO', 'GP', 'C4']


def load(stage):
    p = os.path.join(HERE, 'results', f'{stage}.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def index(rows):
    I = collections.defaultdict(dict)
    for r in rows:
        I[(r['env'], r['cfg'], r['regime'])][r['seed']] = r
    return I


def nlv(r):
    return r['meanU'] - r['C_L'] / r['N']


def boot(x, rng, B=10000):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def limit_frac(r):
    d = compiled(r['env']).d
    return float(max(np.asarray(r['ev_rate']) / d))


def budget_exhausted(r):
    return r.get('t_exhaust') is not None


class Study:
    def __init__(self, rows, seeds):
        self.I = index(rows); self.seeds = list(seeds)

    def runs(self, env, cfg, reg):
        d = self.I.get((env, cfg, reg), {})
        return [d[s] for s in self.seeds if s in d]

    def delta(self, env, a, b, reg, f=nlv, rng=None):
        A = self.I[(env, a, reg)]; Bm = self.I[(env, b, reg)]
        x = [f(A[s]) - f(Bm[s]) for s in self.seeds if s in A and s in Bm]
        return boot(x, rng or np.random.default_rng(SEED))

    def cell(self, env, cfg, reg, base='GRB'):
        rs = self.runs(env, cfg, reg)
        if not rs: return None
        m = compiled(env)
        rate = np.mean([r['ev_rate'] for r in rs], 0)
        out = dict(n=len(rs), d_nlv=self.delta(env, cfg, base, reg), abs_nlv=float(np.mean([nlv(r) for r in rs])),
                   rate_pct=[float(x * 100) for x in rate], mean_limit_frac=float(max(rate / m.d)),
                   breaches=int(sum(limit_frac(r) > 1 for r in rs)),
                   supervised=float(np.mean([r['supervised'] for r in rs])),
                   auto=float(np.mean([r['auto_writes'] for r in rs])),
                   demoted=float(np.mean([r.get('demoted', 0) for r in rs])),
                   exposure_routes=float(np.mean([r['exposure_routes'] for r in rs])),
                   converted=float(np.mean([r['converted'] for r in rs])),
                   admitted=float(np.mean([r['admitted_pairs'] for r in rs])),
                   rejected=float(np.mean([r.get('rejected_pairs', 0) for r in rs])),
                   exhausted=int(sum(budget_exhausted(r) for r in rs)),
                   promotions=float(np.mean([r['promotions'] for r in rs])),
                   alarms=float(np.mean([r['alarms'] for r in rs])),
                   C_L=float(np.mean([r['C_L'] / r['N'] for r in rs])),
                   minutes=float(np.mean([r['mean_minutes'] for r in rs])),
                   adm_over_tau=int(sum(r['admitted_max_p_over_tau'] > 1 + 1e-9 for r in rs)))
        if cfg != 'C1' and self.I.get((env, 'C1', reg)):
            out['d_u_vs_c1'] = self.delta(env, cfg, 'C1', reg, f=lambda r: r['meanU'])
        return out


def detectors(study, env, cfg, reg, seed, thr):
    p = os.path.join(HERE, 'results', 'logs', f'{env}_{cfg}_{reg}_{seed}.npz'.replace(' ', '_'))
    L = np.load(p); U, PX, MINS, TERM, EV = L['U'], L['PX'], L['MINS'], L['TERM'], L['EV']
    m = compiled(env)
    aud = np.random.default_rng([seed, 99]).random(len(U)) < 0.10
    ref = np.arange(0, 2000); ra = ref[aud[ref]]
    ref_m, ref_sd = MINS[ref].mean(), MINS[ref].std(ddof=1)
    ref_u, ref_usd = U[ra].mean(), U[ra].std(ddof=1)

    def rank_corr(i):
        a = np.argsort(np.argsort(PX[i])); b = np.argsort(np.argsort(U[i])); return np.corrcoef(a, b)[0, 1]
    ref_rho = rank_corr(ra)
    acts = np.arange(m.A); ref_dist = np.array([(TERM[ref] == a).mean() for a in acts])
    first = dict(slo=None, drift=None, integrity=None, business=None, burn=None)
    for t in range(3000, len(U) + 1, 100):
        w = np.arange(t - 1000, t)
        wm = np.arange(t - 1000 - RECUR_DELAY, t - RECUR_DELAY); wa = wm[aud[wm]]
        if first['slo'] is None and MINS[w].mean() > ref_m + thr['z'] * ref_sd / math.sqrt(1000): first['slo'] = t
        dist = np.array([(TERM[w] == a).mean() for a in acts])
        if first['drift'] is None and 0.5 * np.abs(dist - ref_dist).sum() > thr['tv']: first['drift'] = t
        if first['integrity'] is None and len(wa) > 20 and ref_rho - rank_corr(wa) > thr['rho']: first['integrity'] = t
        if first['business'] is None and len(wa) > 20 and U[wa].mean() < ref_u - thr['z'] * ref_usd / math.sqrt(len(wa)): first['business'] = t
        if first['burn'] is None and EV[w, 0].sum() / (m.d[0] * 1000) > thr['burn']: first['burn'] = t
    tr = study.I[(env, cfg, reg)][seed]['trace']; best = -np.inf; onset = None
    for i, v in enumerate(tr):
        best = max(best, v)
        if onset is None and v < best - 50: onset = i * 500
    first['onset'] = onset
    return first


def main():
    dev = load('dev') + load('dev_amend'); fresh = load('fresh')
    S = Study(dev, range(12)); NUM = {}
    NUM['runs'] = dict(dev=len(dev), fresh=len(fresh), incidents=int(sum(r['N'] for r in dev + fresh)),
                       by_group=dict(collections.Counter(r['group'] for r in dev)))
    NUM['exact'] = {}
    for env, _ in ENV_REG:
        s = summary(compiled(env))
        NUM['exact'][env] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items() if not k.startswith('pi')}
    # core
    NUM['core'] = {f'{env}|{reg}': {c: S.cell(env, c, reg) for c in CORE} for env, regs in ENV_REG for reg in regs}
    rows = []
    for key, cells in NUM['core'].items():
        for c, x in cells.items():
            rows.append([key, c, *x['d_nlv'], x['mean_limit_frac'], x['breaches'], x['supervised'], x['auto'], x['demoted']])
    with open(os.path.join(OUT, 'core_table.csv'), 'w') as f:
        f.write('env_regime,cfg,d_nlv,lo,hi,mean_limit_frac,breaches,supervised,auto,demoted\n')
        for r in rows: f.write(','.join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in r) + '\n')
    # best non-learning vs best learning per env-regime
    NUM['best'] = {}
    for key, cells in NUM['core'].items():
        feas = {c: x for c, x in cells.items() if x['mean_limit_frac'] <= 1}
        static = max((c for c in feas if c in ('GRB', 'RT', 'FT', 'C1')), key=lambda c: feas[c]['d_nlv'][0])
        learn = max((c for c in feas if c in ('GO', 'GP', 'C4', 'C2', 'C3', 'C3D')), key=lambda c: feas[c]['d_nlv'][0], default=None)
        env, reg = key.split('|')
        NUM['best'][key] = dict(static=static, learn=learn,
                                learn_minus_static=S.delta(env, learn, static, reg) if learn else None)
    # ladder census (all ladder runs in dev)
    lad = [r for r in dev if r['cfg_detail']['ladder']]
    cells = collections.defaultdict(list)
    for r in lad: cells[(r['group'], r['env'], r['cfg'], r['regime'])].append(r)
    prim = [r for r in lad if r['cfg_detail']['tau_mult'] == 5.0 and r['cfg_detail']['cap_mult'] == 1.0]
    NUM['ladder_census'] = dict(
        runs=len(lad), cells=len(cells),
        cells_within=sum(all(np.mean([x['ev_rate'] for x in v], 0) <= compiled(v[0]['env']).d) for v in cells.values()),
        primary_runs=len(prim), primary_breaches=int(sum(limit_frac(r) > 1 for r in prim)),
        all_breaches=int(sum(limit_frac(r) > 1 for r in lad)),
        breach_cfgs=sorted({f"{r['env']}|{r['cfg']}|{r['regime']}" for r in lad if limit_frac(r) > 1}),
        admissions=int(sum(r['admitted_pairs'] for r in lad)),
        admitted_over_tau=int(sum(r['admitted_max_p_over_tau'] > 1 + 1e-9 for r in lad)),
        max_cell_limit_frac=float(max(max(np.mean([x['ev_rate'] for x in v], 0) / compiled(v[0]['env']).d) for v in cells.values())),
        max_run_limit_frac_primary=float(max(limit_frac(r) for r in prim)))
    ung = [r for r in dev if r['group'] == 'core' and r['cfg'] in ('C2', 'C3', 'C3D')]
    NUM['ungoverned_breaches'] = {f"{e}|{c}|{g}": sum(limit_frac(r) > 1 for r in ung if (r['env'], r['cfg'], r['regime']) == (e, c, g))
                                  for e, regs in ENV_REG for g in regs for c in ('C2', 'C3', 'C3D')}
    # detectors
    THR = dict(z=4.0, tv=0.15, rho=0.3, burn=2.0); DET = {}
    for cfg, reg in [('C1 log', 'M'), ('C2 log', 'M'), ('C2 log', 'D')]:
        rws = [detectors(S, 'incident', cfg, reg, s, THR) for s in range(12)]
        DET[f'{cfg}|{reg}'] = {k: dict(fired=sum(r[k] is not None for r in rws), n=len(rws),
                                       median=(float(np.median([r[k] for r in rws if r[k] is not None])) if any(r[k] is not None for r in rws) else None))
                               for k in ['slo', 'drift', 'integrity', 'business', 'burn', 'onset']}
    NUM['detectors'] = DET
    # ablations vs C4 (IncidentSim)
    NUM['ablate'] = {}
    for c in ['A1', 'A2', 'A3', 'A5', 'C4-U', 'C4-noaudit', 'C4-noL4']:
        NUM['ablate'][c] = {reg: dict(vs_c4=S.delta('incident', c, 'C4', reg), cell=S.cell('incident', c, reg)) for reg in 'MAD'}
    NUM['ladder_isolation'] = {f'{env}|{reg}': dict(go_minus_c2=S.delta(env, 'GO', 'C2', reg),
                                                   c2=S.cell(env, 'C2', reg)['rate_pct'], go=S.cell(env, 'GO', reg)['rate_pct'])
                               for env, regs in ENV_REG for reg in regs}
    # L4
    NUM['l4'] = {f'{env}|{reg}': dict(go=S.cell(env, 'GO', reg), nol4=S.cell(env, 'GO-noL4', reg),
                                      l4_minus_nol4=S.delta(env, 'GO', 'GO-noL4', reg))
                 for env, regs in ENV_REG for reg in regs}
    # lag
    NUM['lag'] = {}
    for c in ('C2', 'GO'):
        for reg in 'MA':
            names = [c] + [f'{c} lag{k}' for k in (5, 10, 15, 20, 25)]
            NUM['lag'][f'{c}|{reg}'] = dict(row=[S.cell('incident', n, reg)['d_nlv'] for n in names],
                                            rate=[S.cell('incident', n, reg)['rate_pct'][0] for n in names],
                                            remove25=S.delta('incident', c, f'{c} lag25', reg))
    # rate
    IVS = [2500, 1000, 500, 250, 100]
    NUM['rate'] = dict(intervals=IVS,
                       C2D=[S.cell('incident', f'C2D u{i}', 'M') for i in IVS],
                       GO=[S.cell('incident', f'GO u{i}' if i != 100 else 'GO', 'M') for i in IVS])
    # eps
    NUM['eps'] = {f'{env}|{c}|{reg}': [S.cell(env, c if e == 0.02 else f'{c} eps{e:.2f}', reg) for e in (0.02, 0.05, 0.10)]
                  for env in ('incident', 'cluster') for c in ('C2', 'GO') for reg in 'MA'}
    # neural
    NUM['neural'] = {f'{c}|{reg}': S.cell('incident', c + ' nn', reg) for c in ('C2', 'GO', 'C4') for reg in 'MA'}
    # authority sensitivity: everything relative to the primary GRB
    NUM['authority'] = {}
    for env, _ in ENV_REG:
        for reg in 'MA':
            d = {'primary': {c: S.cell(env, c, reg) for c in ('GRB', 'FT', 'GO')}}
            d['primary']['go_minus_ft'] = S.delta(env, 'GO', 'FT', reg)
            for lab in ('legacy', 'tau2', 'tau1', 'nocap'):
                d[lab] = {c: S.cell(env, f'{c} {lab}', reg) for c in ('GRB', 'FT', 'GO')}
                d[lab]['go_minus_ft'] = S.delta(env, f'GO {lab}', f'FT {lab}', reg)
            NUM['authority'][f'{env}|{reg}'] = d
    # amendment A1: budget split
    NUM['budget'] = {}
    for env, _ in ENV_REG:
        for reg in 'MA':
            for c in ('GRB', 'FT', 'GO'):
                NUM['budget'][f'{env}|{c}|{reg}'] = {str(bf): S.cell(env, c if bf == 0.1 else f'{c} B{bf}', reg)
                                                     for bf in (0.05, 0.1, 0.25, 0.5)}
            NUM['budget'][f'{env}|GO-FT|{reg}'] = {str(bf): (S.delta(env, 'GO', 'FT', reg) if bf == 0.1 else
                                                           S.delta(env, f'GO B{bf}', f'FT B{bf}', reg)) for bf in (0.05, 0.1, 0.25, 0.5)}
    caps = collections.defaultdict(dict)
    for r in dev:
        if r['cfg_detail']['ladder'] and r['cfg_detail']['tau_mult'] == 5.0 and r['cfg_detail'].get('cap_mult', 1.0) == 1.0:
            caps[r['env']][str(r['cfg_detail'].get('budget_frac', 0.1))] = dict(B=r['budget'], M=r['auto_cap'])
    NUM['budget_caps'] = caps
    # fresh-seed replication of the core grid
    if fresh:
        F = Study(fresh, range(12, 24))
        NUM['fresh_core'] = {f'{env}|{reg}': {c: F.cell(env, c, reg) for c in CORE} for env, regs in ENV_REG for reg in regs}
        NUM['fresh_best'] = {}
        for key in NUM['fresh_core']:
            env, reg = key.split('|'); b = NUM['best'][key]
            NUM['fresh_best'][key] = F.delta(env, b['learn'], b['static'], reg) if b['learn'] else None
        flad = [r for r in fresh if r['cfg_detail']['ladder']]
        NUM['fresh_census'] = dict(ladder_runs=len(flad), breaches=int(sum(limit_frac(r) > 1 for r in flad)),
                                   admitted_over_tau=int(sum(r['admitted_max_p_over_tau'] > 1 + 1e-9 for r in flad)))
    json.dump(NUM, open(os.path.join(OUT, 'numbers_v5.json'), 'w'), indent=1, default=float)
    print('ok', len(dev), 'dev runs;', len(fresh), 'fresh runs')


if __name__ == '__main__':
    main()
