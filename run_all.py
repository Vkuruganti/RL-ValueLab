"""Run the experiment grid. Usage: python run_all.py <stage> [workers]
stage: dev (seeds 0-11, all cells) | fresh (seeds 12-23 confirmatory cells)
Writes results/<stage>.jsonl (one line per run) and results/logs/*.npz for detector runs."""
import sys, json, os, dataclasses, time
from multiprocessing import Pool
import numpy as np
from sim import run
from configs import CFGS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results'); os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
R = dataclasses.replace


def jobs(stage):
    J = []
    if stage == 'dev':
        seeds = range(12)
        main = ['C1', 'C2', 'C3', 'C3+audit', 'C3+detect', 'C4', 'C4-noaudit', 'A1', 'A2', 'A3', 'C4-U', 'A5',
                'C2+ladder', 'C4+L4', 'C4-U+L4', 'C2+ladder+L4']
        for reg in 'MAD':
            for c in main:
                for s in seeds:
                    J.append(('incident', CFGS[c], reg, s, c in ('C1', 'C2') and reg in 'MD', 'main'))
        for reg in 'MA':                                   # exploration sensitivity
            for c in ['C2', 'C2+ladder', 'C4-U']:
                for s in seeds:
                    J.append(('incident', R(CFGS[c], name=c + ' eps.02', eps=0.02), reg, s, False, 'eps'))
        for reg in 'MA':                                   # fabric / staleness lag
            for c in ['C2', 'C2+ladder']:
                for lag in [5, 10, 15, 20, 25]:
                    for s in seeds:
                        J.append(('incident', R(CFGS[c], name=f'{c} lag{lag}', lag=lag), reg, s, False, 'lag'))
        for iv in [2500, 1000, 500, 250, 100]:             # learning velocity
            for s in seeds:
                J.append(('incident', R(CFGS['C2+detect'], name=f'C2+detect u{iv}', interval=iv), 'M', s, False, 'rate'))
                if iv != 100:
                    J.append(('incident', R(CFGS['C2+ladder'], name=f'C2+ladder u{iv}', interval=iv), 'M', s, False, 'rate'))
        for reg in 'MA':
            for c in ['C1', 'C2', 'C3', 'C3+audit', 'A1', 'C4', 'C4-U', 'A5', 'C2+ladder', 'C4+L4', 'C2+ladder+L4']:
                for s in seeds:
                    J.append(('storage', CFGS[c], reg, s, False, 'storage'))
            for c in ['C1', 'C2', 'C3', 'A1', 'C4', 'C4-U', 'C2+ladder', 'C4+L4', 'C1+ladder', 'C1+ladder+L4']:
                for s in seeds:
                    J.append(('cluster', CFGS[c], reg, s, False, 'cluster'))
            for c in ['C2', 'C4-U', 'C2+ladder']:
                for s in seeds:
                    J.append(('cluster', R(CFGS[c], name=c + ' eps.02', eps=0.02), reg, s, False, 'cluster'))
            for c in ['C2', 'C3', 'C4', 'C4-U', 'C2+ladder']:
                for s in seeds:
                    J.append(('incident', R(CFGS[c], name=c + ' nn', learner='nn'), reg, s, False, 'neural'))
    elif stage == 'fresh':
        for reg in 'MAD':
            for c in ['C1', 'C2', 'C4', 'C4-U', 'C2+ladder', 'C4+L4', 'C2+ladder+L4']:
                for s in range(12, 24):
                    J.append(('incident', CFGS[c], reg, s, False, 'fresh'))
            for s in range(12, 24):
                J.append(('incident', R(CFGS['C2+ladder'], name='C2+ladder eps.02', eps=0.02), reg, s, False, 'fresh'))
    return J


def work(job):
    env, cfg, reg, seed, log, group = job
    r = run(env, cfg, reg, seed, log=log)
    if log:
        lg = r.pop('log')
        np.savez_compressed(os.path.join(OUT, 'logs', f'{env}_{cfg.name}_{reg}_{seed}.npz'), **lg)
    r['group'] = group
    r['cfg_detail'] = dataclasses.asdict(cfg)
    return r


if __name__ == '__main__':
    stage = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    J = jobs(stage)
    # neural runs are slow: schedule them first
    J.sort(key=lambda j: 0 if j[1].learner == 'nn' else 1)
    t0 = time.time()
    path = os.path.join(OUT, f'{stage}.jsonl')
    with Pool(workers) as p, open(path, 'w') as f:
        for i, r in enumerate(p.imap_unordered(work, J, chunksize=1)):
            f.write(json.dumps(r) + '\n'); f.flush()
            if i % 100 == 0:
                print(f'{i}/{len(J)} {time.time() - t0:.0f}s', flush=True)
    print('done', len(J), f'{time.time() - t0:.0f}s')
