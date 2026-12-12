"""Unified protocol v5 grid (see PROTOCOL_V5.md).

Usage (from the repository root):
    python v5/grid_v5.py dev [workers]     # development seeds 0-11, all groups
    python v5/grid_v5.py dev_amend [workers] # amendment A1 on development seeds
    python v5/grid_v5.py fresh [workers]   # confirmatory seeds 12-23: core + amendment A1
Writes v5/results/<stage>.jsonl and v5/results/logs/*.npz (detector runs).
"""
import dataclasses
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_v5 import Cfg, run  # noqa: E402

R = dataclasses.replace
LADDER = dict(ladder=True, reject=True)
C4_BASE = dict(learn='batch', interval=2500, value='lcb', business=True, integrity=True,
               constraint='ladder', canary='audit', explore='tiered', audit=0.10, eps=0.02, **LADDER)

CORE = {
    'C1': Cfg('C1'),
    'GRB': Cfg('GRB', **LADDER),
    'RT': Cfg('RT', baseline='read_tree', **LADDER),
    'FT': Cfg('FT', baseline='frozen_tree', **LADDER),
    'C2': Cfg('C2', learn='online', interval=100, eps=0.02),
    'C3': Cfg('C3', learn='batch', interval=2500, value='point', canary='proxy', eps=0.02),
    'C3D': Cfg('C3D', learn='batch', interval=2500, value='point', canary='proxy', detect=True, audit=0.10, eps=0.02),
    'GO': Cfg('GO', learn='online', interval=100, eps=0.02, **LADDER),
    'GP': Cfg('GP', learn='online', interval=2500, eps=0.02, **LADDER),
    'C4': Cfg('C4', **C4_BASE),
}
ABLATE = {
    'A1': Cfg('A1', **{**C4_BASE, 'ladder': False, 'reject': False, 'constraint': 'plain'}),
    'A2': Cfg('A2', **{**C4_BASE, 'integrity': False}),
    'A3': Cfg('A3', **{**C4_BASE, 'value': 'point'}),
    'A5': Cfg('A5', **{**C4_BASE, 'business': False}),
    'C4-U': Cfg('C4-U', **{**C4_BASE, 'explore': 'uniform'}),
    'C4-noaudit': Cfg('C4-noaudit', **{**C4_BASE, 'business': False, 'integrity': False, 'canary': 'proxy', 'audit': 0.0}),
    'C4-noL4': Cfg('C4-noL4', **{**C4_BASE, 'reject': False}),
}
AUTHORITY = [('legacy', dict(overflow='fallback')), ('tau2', dict(tau_mult=2.0)),
             ('tau1', dict(tau_mult=1.0)), ('nocap', dict(cap_mult=math.inf))]
ENV_REG = [('incident', 'MAD'), ('storage', 'MA'), ('cluster', 'MA')]


def jobs(stage):
    J = []  # (env, cfg, regime, seed, log, trace_every, group)
    if stage == 'fresh':
        for env, regs in ENV_REG:
            for reg in regs:
                for c in CORE.values():
                    for s in range(12, 24):
                        J.append((env, c, reg, s, False, 0, 'core'))
        return J
    seeds = range(12)
    for env, regs in ENV_REG:
        for reg in regs:
            for c in CORE.values():
                for s in seeds:
                    J.append((env, c, reg, s, False, 0, 'core'))
    for reg in 'MD':
        for c in ('C1', 'C2'):
            for s in seeds:
                J.append(('incident', R(CORE[c], name=c + ' log'), reg, s, True, 500, 'detect'))
    for reg in 'MAD':
        for c in ABLATE.values():
            for s in seeds:
                J.append(('incident', c, reg, s, False, 0, 'ablate'))
    for env, regs in ENV_REG:
        for reg in regs:
            for s in seeds:
                J.append((env, R(CORE['GO'], name='GO-noL4', reject=False), reg, s, False, 0, 'l4'))
    for reg in 'MA':
        for c in ('C2', 'GO'):
            for lag in (5, 10, 15, 20, 25):
                for s in seeds:
                    J.append(('incident', R(CORE[c], name=f'{c} lag{lag}', lag=lag), reg, s, False, 0, 'lag'))
    c2d = Cfg('C2D', learn='online', interval=100, detect=True, audit=0.10, eps=0.02)
    for iv in (2500, 1000, 500, 250, 100):
        for s in seeds:
            J.append(('incident', R(c2d, name=f'C2D u{iv}', interval=iv), 'M', s, False, 0, 'rate'))
            if iv != 100:
                J.append(('incident', R(CORE['GO'], name=f'GO u{iv}', interval=iv), 'M', s, False, 0, 'rate'))
    for env in ('incident', 'cluster'):
        for reg in 'MA':
            for c in ('C2', 'GO'):
                for e in (0.05, 0.10):
                    for s in seeds:
                        J.append((env, R(CORE[c], name=f'{c} eps{e:.2f}', eps=e), reg, s, False, 0, 'eps'))
    for reg in 'MA':
        for c in ('C2', 'GO', 'C4'):
            for s in seeds:
                J.append(('incident', R(CORE[c], name=c + ' nn', learner='nn'), reg, s, False, 0, 'neural'))
    for env, _ in ENV_REG:
        for reg in 'MA':
            for label, kw in AUTHORITY:
                for c in ('GRB', 'FT', 'GO'):
                    for s in seeds:
                        J.append((env, R(CORE[c], name=f'{c} {label}', **kw), reg, s, False, 0, 'authority'))
    return J


BUDGET_FRACS = (0.05, 0.25, 0.5)


def amendment_jobs(seeds):
    """Amendment A1 (PROTOCOL_V5.md): split of the incident-level limit between B and M."""
    J = []
    for env, _ in ENV_REG:
        for reg in 'MA':
            for bf in BUDGET_FRACS:
                for c in ('GRB', 'FT', 'GO'):
                    for s in seeds:
                        J.append((env, R(CORE[c], name=f'{c} B{bf}', budget_frac=bf), reg, s, False, 0, 'budget'))
    return J


def work(job):
    env, cfg, reg, seed, log, trace_every, group = job
    r = run(env, cfg, reg, seed, log=log, trace_every=trace_every)
    if log:
        lg = r.pop('log')
        np.savez_compressed(os.path.join(HERE, 'results', 'logs', f'{env}_{cfg.name}_{reg}_{seed}.npz'.replace(' ', '_')), **lg)
    r['group'] = group
    r['cfg_detail'] = {k: (str(v) if isinstance(v, float) and math.isinf(v) else v)
                       for k, v in dataclasses.asdict(cfg).items()}
    return r


if __name__ == '__main__':
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    J = jobs(stage) if stage in ('dev', 'fresh') else []
    if stage == 'dev_amend':
        J = amendment_jobs(range(12))
    elif stage == 'fresh':
        J += amendment_jobs(range(12, 24))
    os.makedirs(os.path.join(HERE, 'results', 'logs'), exist_ok=True)
    path = os.path.join(HERE, 'results', f'{stage}.jsonl')
    with Pool(workers) as p, open(path, 'w') as f:
        for i, r in enumerate(p.imap_unordered(work, J, chunksize=2)):
            f.write(json.dumps(r, default=float) + '\n'); f.flush()
            if i % 200 == 0:
                print(f'{i}/{len(J)}', flush=True)
    print('complete', stage, len(J))
