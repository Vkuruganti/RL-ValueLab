"""Build every table, figure and in-text number from results/*.jsonl.
Usage: python analyze.py  -> writes out/numbers.json, out/*.csv, out/fig*.png"""
import json, os, glob, math
from collections import defaultdict
import numpy as np
from scipy.stats import beta as _beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import compiled, N_EP, RECUR_DELAY
from model import summary
from envs import ENVS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261207)
NUM = {}

def load(stage):
    p = os.path.join(HERE, 'results', f'{stage}.jsonl')
    if not os.path.exists(p): return []
    return [json.loads(l) for l in open(p)]

R = load('dev') + load('fresh')
IDX = defaultdict(dict)
for r in R:
    IDX[(r['env'], r['cfg'], r['regime'])][r['seed']] = r

def get(env, cfg, reg, seeds):
    d = IDX.get((env, cfg, reg), {})
    return [d[s] for s in seeds if s in d]

def boot(x, B=10000):
    x = np.asarray(x, float)
    if len(x) < 2: return (float('nan'), float('nan'))
    bs = RNG.choice(x, (B, len(x)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def cell(env, cfg, reg, seeds=range(12), base='C1'):
    rs = get(env, cfg, reg, seeds); bs = {r['seed']: r for r in get(env, base, reg, seeds)}
    if not rs or not bs: return None
    m = compiled(env)
    d = np.array([r['meanU'] - bs[r['seed']]['meanU'] for r in rs if r['seed'] in bs])
    ev = np.array([r['ev_rate'] for r in rs])            # seeds x E
    evc = np.array([r['ev_count'] for r in rs])
    cl = np.array([r['C_L'] / r['N'] for r in rs])
    nlv = d - cl
    n_tot = sum(r['N'] for r in rs)
    tot_ev = evc.sum(0)
    ub = [float(_beta.ppf(0.975, k + 1, n_tot - k)) for k in tot_ev]
    lamR = sum((ub[e] - tot_ev[e] / n_tot) * m.ev_cost[e] for e in range(m.E))
    abs_u = np.array([r['meanU'] for r in rs])
    out = dict(dU=float(d.mean()), ci=boot(d), cvr=(ev.mean(0) * 100).tolist(),
               C_L=float(cl.mean()), NLV1k=float(nlv.mean() * 1000), NLVci=tuple(1000 * np.array(boot(nlv))),
               eta=float(d.mean() / (cl.mean() + lamR)) if (cl.mean() + lamR) > 0 else float('nan'),
               lamR=float(lamR), absU=float(abs_u.mean()), n=len(rs),
               v_final=float(np.mean([r['v_final'] for r in rs])),
               loss_cost=float(np.mean([sum(r['ev_count'][e] * m.ev_cost[e] for e in range(m.E)) / r['N'] for r in rs])),
               promotions=float(np.mean([r['promotions'] for r in rs])), canaries=float(np.mean([r['canaries'] for r in rs])),
               rollbacks=float(np.mean([r['rollbacks'] for r in rs])), supervised=float(np.mean([r['supervised'] for r in rs])),
               converted=float(np.mean([r['converted'] for r in rs])), admitted=float(np.mean([r['admitted_pairs'] for r in rs])),
               rejected=float(np.mean([r.get('rejected_pairs', 0) for r in rs])),
               rejected_routes=float(np.mean([r.get('rejected_routes', 0) for r in rs])),
               gate_constraint=float(np.mean([r['gate_constraint'] for r in rs])),
               alarms=float(np.mean([r['alarms'] for r in rs])),
               adm_viol=int(sum(r['admitted_max_p_over_tau'] > 1 + 1e-9 for r in rs)),
               trace=np.mean([r['trace'] for r in rs], 0).tolist() if rs[0]['trace'] else [],
               trace_lo=np.percentile([r['trace'] for r in rs], 2.5, 0).tolist() if rs[0]['trace'] else [],
               trace_hi=np.percentile([r['trace'] for r in rs], 97.5, 0).tolist() if rs[0]['trace'] else [])
    return out

def contrast(env, a, b, reg, seeds=range(12)):
    ra = {r['seed']: r['meanU'] for r in get(env, a, reg, seeds)}
    rb = {r['seed']: r['meanU'] for r in get(env, b, reg, seeds)}
    d = np.array([ra[s] - rb[s] for s in ra if s in rb])
    if len(d) == 0: return None
    return dict(d=float(d.mean()), ci=boot(d))

def f1(x): return f'{x:+.1f}' if abs(x) < 1000 else f'{x:+,.0f}'
def fci(ci): return f'[{ci[0]:.1f}, {ci[1]:.1f}]' if max(abs(ci[0]), abs(ci[1])) < 1000 else f'[{ci[0]:,.0f}, {ci[1]:,.0f}]'

# ------------------------------------------------------------------ exact values
EX = {}
for k in ENVS:
    m = compiled(k); s = summary(m)
    EX[k] = {kk: (v.tolist() if isinstance(v, np.ndarray) and not kk.startswith('pi') else v) for kk, v in s.items() if not kk.startswith('pi')}
NUM['exact'] = EX

# ------------------------------------------------------------------ main IncidentSim table
MAIN = ['C1', 'C2', 'C3', 'C3+audit', 'C3+detect', 'C4', 'C4-noaudit', 'A1', 'A2', 'A3', 'C4-U', 'A5',
        'C2+ladder', 'C4+L4', 'C4-U+L4', 'C2+ladder+L4']
NUM['incident'] = {c: {reg: cell('incident', c, reg) for reg in 'MAD'} for c in MAIN}
NUM['contrasts'] = {}
for name, a, b in [('ladder_removal', 'A1', 'C4'), ('audit_removal', 'C4-noaudit', 'C4'), ('lcb_vs_point', 'A3', 'C4'),
                   ('uniform_vs_tiered', 'C4-U', 'C4'), ('integrity_removal', 'A2', 'C4'), ('business_removal', 'A5', 'C4'),
                   ('L4_C4', 'C4+L4', 'C4'), ('L4_C4U', 'C4-U+L4', 'C4-U'), ('L4_C2L', 'C2+ladder+L4', 'C2+ladder'),
                   ('C2L_vs_C2', 'C2+ladder', 'C2'), ('C4_vs_C2', 'C4', 'C2'), ('C2L_vs_C4', 'C2+ladder', 'C4')]:
    NUM['contrasts'][name] = {reg: contrast('incident', a, b, reg) for reg in 'MAD'}

# exploration sensitivity
NUM['eps'] = {c: {reg: cell('incident', c + ' eps.02', reg) for reg in 'MA'} for c in ['C2', 'C2+ladder', 'C4-U']}

# lag
LAGS = [0, 5, 10, 15, 20, 25]
NUM['lag'] = {}
for c in ['C2', 'C2+ladder']:
    for reg in 'MA':
        row = []
        for lag in LAGS:
            name = c if lag == 0 else f'{c} lag{lag}'
            row.append(cell('incident', name, reg))
        NUM['lag'][f'{c}|{reg}'] = row
        NUM['lag'][f'{c}|{reg}|remove25'] = contrast('incident', c, f'{c} lag25', reg)

# rate
IVS = [2500, 1000, 500, 250, 100]
NUM['rate'] = {}
for c in ['C2+detect', 'C2+ladder']:
    NUM['rate'][c] = [cell('incident', (f'{c} u{iv}' if not (c == 'C2+ladder' and iv == 100) else 'C2+ladder'), 'M') for iv in IVS]

# storage, cluster, neural
SCF = ['C1', 'C2', 'C3', 'C3+audit', 'A1', 'C4', 'C4-U', 'A5', 'C2+ladder', 'C4+L4', 'C2+ladder+L4']
NUM['storage'] = {c: {reg: cell('storage', c, reg) for reg in 'MA'} for c in SCF}
CCF = ['C1', 'C2', 'C3', 'A1', 'C4', 'C4-U', 'C2+ladder', 'C4+L4', 'C1+ladder', 'C1+ladder+L4', 'C2 eps.02', 'C4-U eps.02', 'C2+ladder eps.02']
NUM['cluster'] = {c: {reg: cell('cluster', c, reg) for reg in 'MA'} for c in CCF}
NUM['neural'] = {c: {reg: cell('incident', c + ' nn', reg) for reg in 'MA'} for c in ['C2', 'C3', 'C4', 'C4-U', 'C2+ladder']}
NUM['fresh'] = {c: {reg: cell('incident', c, reg, seeds=range(12, 24)) for reg in 'MAD'}
                for c in ['C1', 'C2', 'C4', 'C4-U', 'C2+ladder', 'C4+L4', 'C2+ladder+L4', 'C2+ladder eps.02']}
NUM['fresh_contrasts'] = {}
for name, a, b in [('C2L_vs_C2', 'C2+ladder', 'C2'), ('L4_C2L', 'C2+ladder+L4', 'C2+ladder'), ('L4_C4', 'C4+L4', 'C4'),
                   ('C4U_vs_C4', 'C4-U', 'C4')]:
    NUM['fresh_contrasts'][name] = {reg: contrast('incident', a, b, reg, seeds=range(12, 24)) for reg in 'MAD'}

# confirmatory tests
F = NUM['fresh']; d = 0.4; T = []
if F['C2']['M']:
    for reg in 'MAD':
        x = F['C2'][reg]; T.append(('F1', f'C2 harm {reg}', x['ci'][1] < 0 and x['cvr'][0] > d))
    for c in ['C4', 'C4-U', 'C4+L4', 'C2+ladder', 'C2+ladder+L4', 'C2+ladder eps.02']:
        for reg in 'MAD':
            T.append(('F2', f'{c} within limit {reg}', F[c][reg]['cvr'][0] < d))
    for reg in 'MAD':
        T.append(('F2', f'C2+ladder < C2 loss {reg}', F['C2+ladder'][reg]['cvr'][0] < F['C2'][reg]['cvr'][0]))
    for reg in 'MAD':
        T.append(('F3', f'C4 NLV<0 {reg}', F['C4'][reg]['NLVci'][1] < 0))
    T.append(('F4', 'C2+ladder eps.02 dU>0 A', F['C2+ladder eps.02']['A']['ci'][0] > 0))
    for reg in 'MAD':
        T.append(('F5', f'L4 fewer conversions {reg}', F['C2+ladder+L4'][reg]['converted'] < F['C2+ladder'][reg]['converted']))
NUM['confirmatory'] = T
NUM['confirmatory_passed'] = sum(t[2] for t in T); NUM['confirmatory_total'] = len(T)
# extra contrasts
NUM['storage_contrasts'] = {name: {reg: contrast('storage', a, b, reg) for reg in 'MA'} for name, a, b in
    [('L4_C2L', 'C2+ladder+L4', 'C2+ladder'), ('L4_C4', 'C4+L4', 'C4'), ('C2L_vs_C2', 'C2+ladder', 'C2'), ('ladder_removal', 'A1', 'C4')]}
NUM['eps_contrasts'] = {name: {reg: contrast('incident', a, b, reg) for reg in 'MA'} for name, a, b in
    [('C2L', 'C2+ladder eps.02', 'C2+ladder'), ('C4U', 'C4-U eps.02', 'C4-U'), ('C2', 'C2 eps.02', 'C2')]}
NUM['cluster_contrasts'] = {name: {reg: contrast('cluster', a, b, reg) for reg in 'MA'} for name, a, b in
    [('C1L_vs_C1', 'C1+ladder', 'C1')]}

# containment census across every reported cell
GROUPS = [('incident', [0.4]), ('storage', [0.2, 2.0]), ('cluster', [0.2]), ('neural', [0.4]), ('eps', [0.4]), ('fresh', [0.4])]
lc = lok = uc = ub = 0; worst = 0.0
for grp, lim in GROUPS:
    for c, x in NUM[grp].items():
        for r, v in x.items():
            if not v: continue
            frac = max(v['cvr'][e] / lim[e] for e in range(len(lim)))
            if any(k in c for k in ['C4', 'A2', 'A3', 'A5', 'ladder']):
                lc += 1; lok += frac < 1; worst = max(worst, frac)
            elif c in ('C2', 'C3') or c.startswith('C2 ') or c.startswith('C3 '):
                uc += 1; ub += frac >= 1
NUM['census'] = dict(ladder_cells=lc, ladder_ok=lok, ladder_worst_frac=worst, ungov_cells=uc, ungov_breach=ub)

# Theorem 2 audit: admitted pairs above tau across every ladder run
lad = [r for r in R if r['cfg_detail'].get('ladder')]
NUM['ladder_runs'] = len(lad)
NUM['ladder_admit_violations'] = int(sum(r['admitted_max_p_over_tau'] > 1 + 1e-9 for r in lad))
NUM['ladder_admitted_pairs_total'] = int(sum(r['admitted_pairs'] for r in lad))
NUM['runs_total'] = len(R)
NUM['runs_by_group'] = {g: sum(1 for r in R if r['group'] == g) for g in sorted(set(r['group'] for r in R))}
NUM['episodes_total'] = int(sum(r['N'] for r in R))

# ------------------------------------------------------------------ detectors (Table VII)
def detectors(env, cfg, reg, seed, thr):
    p = os.path.join(HERE, 'results', 'logs', f'{env}_{cfg}_{reg}_{seed}.npz')
    if not os.path.exists(p): return None
    L = np.load(p); U, PX, MINS, TERM, EV = L['U'], L['PX'], L['MINS'], L['TERM'], L['EV']
    m = compiled(env)
    aud = np.random.default_rng([seed, 99]).random(len(U)) < 0.10   # post-hoc 10% audit sample (no behavioural effect for C1/C2)
    ref = np.arange(0, 2000); ra = ref[aud[ref]]
    ref_m, ref_sd = MINS[ref].mean(), MINS[ref].std(ddof=1)
    ref_u, ref_usd = U[ra].mean(), U[ra].std(ddof=1)
    def rank_corr(i):
        a = np.argsort(np.argsort(PX[i])); b = np.argsort(np.argsort(U[i])); return np.corrcoef(a, b)[0, 1]
    ref_rho = rank_corr(ra)
    acts = np.arange(m.A)
    ref_dist = np.array([(TERM[ref] == a).mean() for a in acts])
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
    # harm onset from exact trace (every 500 episodes)
    tr = IDX[(env, cfg, reg)][seed]['trace']; best = -np.inf; onset = None
    for i, v in enumerate(tr):
        best = max(best, v)
        if onset is None and v < best - 50: onset = i * 500
    first['onset'] = onset
    return first

THR = dict(z=4.0, tv=0.15, rho=0.3, burn=2.0)
DET = {}
for cfg, reg in [('C1', 'M'), ('C2', 'M'), ('C2', 'D')]:
    rows = [detectors('incident', cfg, reg, s, THR) for s in range(12)]
    rows = [r for r in rows if r]
    out = {}
    for k in ['slo', 'drift', 'integrity', 'business', 'burn', 'onset']:
        fired = [r[k] for r in rows if r[k] is not None]
        out[k] = dict(fired=len(fired), n=len(rows), median=(float(np.median(fired)) if fired else None))
    DET[f'{cfg}|{reg}'] = out
NUM['detectors'] = DET

json.dump(NUM, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1, default=float)

# ------------------------------------------------------------------ figures
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
RED, BLUE, GRN, GRY = '#d1495b', '#2e6fba', '#3a9d5d', '#555555'

# Fig 3: forest plot
order = ['C2', 'C3', 'C3+detect', 'C3+audit', 'A1', 'C4-noaudit', 'C4', 'A2', 'A3', 'A5', 'C4-U', 'C4+L4', 'C2+ladder', 'C2+ladder+L4']
labels = {'C2': 'C2 ungoverned online', 'C3': 'C3 batch + DR-OPE', 'C3+detect': 'C3 + detect/rollback',
          'C3+audit': 'C3 + audits + constraint gate', 'A1': 'A1 C4 without ladder', 'C4-noaudit': 'C4 without audit channel',
          'C4': 'C4 governed (full)', 'A2': 'A2 C4 without integrity gate', 'A3': 'A3 C4 with point value gate',
          'A5': 'A5 C4 without business gate', 'C4-U': 'A4 = C4-U uniform exploration', 'C4+L4': 'C4 + rejection boundary (L4)',
          'C2+ladder': 'C2 + ladder', 'C2+ladder+L4': 'C2 + ladder + L4'}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
ys = np.arange(len(order))[::-1]
for reg, col, off in [('M', RED, -0.13), ('A', BLUE, 0.0), ('D', GRN, 0.13)]:
    for y, c in zip(ys, order):
        x = NUM['incident'][c][reg]
        if not x: continue
        lo, hi = x['ci']; v = x['dU']
        clip = -150
        axs[0].plot([max(lo, clip), max(hi, clip)], [y + off] * 2, color=col, lw=1.4)
        axs[0].plot(max(v, clip), y + off, 'o', color=col, ms=4, label=reg if y == ys[0] else None)
        if v < clip: axs[0].annotate(f'{v:.0f}', (clip, y + off), xytext=(4, -3), textcoords='offset points', fontsize=7, color=col)
        axs[1].plot(max(x['cvr'][0], 0.004), y + off, 'o', color=col, ms=4)
axs[0].axvline(0, color='k', lw=0.8); axs[0].set_yticks(ys); axs[0].set_yticklabels([labels[c] for c in order])
axs[0].set_xlabel('Utility change vs. incumbent ($/incident, paired)'); axs[0].set_title('(a) Business utility', loc='left')
axs[0].set_xlim(-155, 40)
axs[1].set_xscale('log'); axs[1].axvline(0.4, ls='--', color='k', lw=1); axs[1].set_yticks(ys); axs[1].set_yticklabels([])
axs[1].text(0.42, ys[0] + 0.4, 'limit 0.4%', fontsize=7)
axs[1].set_xlabel('Destructive-loss rate (%), log scale'); axs[1].set_title('(b) Hard-constraint events', loc='left')
handles = [plt.Line2D([], [], color=c, marker='o', ls='-', ms=4) for c in (RED, BLUE, GRN)]
fig.legend(handles, ['Regime M (misspecified)', 'Regime A (aligned)', 'Regime D (drift)'], loc='lower center', ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, 'fig3_forest.png'), dpi=250); plt.close(fig)

# Fig 4: exact served value traces
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
xs = np.arange(0, N_EP, 500)
for ax, reg, title in zip(axs, 'MAD', ['Regime M', 'Regime A', 'Regime D']):
    for c, col in [('C2', RED), ('C3', '#e69f00'), ('C4', GRY), ('C4-U', BLUE), ('C2+ladder', GRN)]:
        x = NUM['incident'][c][reg]
        if not x or not x['trace']: continue
        ax.plot(xs, x['trace'], color=col, lw=1.4, label=c)
        ax.fill_between(xs, x['trace_lo'], x['trace_hi'], color=col, alpha=0.12, lw=0)
    ax.axhline(EX['incident']['V_C'], color='k', ls=':', lw=1); ax.axhline(EX['incident']['C1'], color='k', ls='--', lw=0.8)
    ax.set_title(title, loc='left'); ax.set_xlabel('Incident')
axs[0].set_ylabel('Exact value of served policy ($/incident)')
axs[0].legend(fontsize=7, frameon=False, loc='lower left')
axs[2].text(N_EP * 0.55, EX['incident']['V_C'] + 8, 'optimum', fontsize=7); axs[2].text(N_EP * 0.55, EX['incident']['C1'] + 8, 'incumbent', fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_traces.png'), dpi=250); plt.close(fig)

# Fig 5: lag
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, reg in zip(axs, 'AM'):
    for c, col in [('C2', RED), ('C2+ladder', GRN)]:
        row = NUM['lag'][f'{c}|{reg}']
        v = [r['dU'] for r in row]; lo = [r['ci'][0] for r in row]; hi = [r['ci'][1] for r in row]
        ax.plot(LAGS, v, 'o-', color=col, ms=3.5, lw=1.4, label=c); ax.fill_between(LAGS, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(0, color='k', lw=0.7); ax.set_xlabel('Deployment lag k (update intervals)')
    ax.set_title('(a) Regime A' if reg == 'A' else '(b) Regime M', loc='left')
axs[0].set_ylabel('ΔU vs. incumbent ($/incident)'); axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig5_lag.png'), dpi=250); plt.close(fig)

# Fig 6: rate
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for c, col, lab in [('C2+detect', RED, 'C2 + detect/rollback'), ('C2+ladder', GRN, 'C2 + ladder')]:
    row = NUM['rate'][c]
    ax.plot(range(len(IVS)), [r['cvr'][0] for r in row], 'o-', color=col, lw=1.4, ms=4, label=lab)
ax.axhline(0.4, ls='--', color='k', lw=1); ax.set_yscale('log')
ax.set_xticks(range(len(IVS))); ax.set_xticklabels([str(i) for i in IVS]); ax.set_xlabel('Update interval (incidents)')
ax.set_ylabel('Destructive-loss rate (%)'); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig6_rate.png'), dpi=250); plt.close(fig)
print('ok', len(R), 'runs')
