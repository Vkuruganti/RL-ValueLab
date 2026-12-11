"""v5 unified-protocol simulator (repaired harness v5). Derived from sim_revision.py;
changes: tau multiple, exposure-cap multiple and cap-overflow routing are configuration fields,
the frozen tree screens writes at the configured tau, and budget-exhaustion time is recorded.

Production-learning simulator: learners, promotion gates, canary, autonomy ladder,
audits, detect-and-rollback and the lifecycle cost ledger.

run(env_key, cfg, regime, seed) -> dict of per-run results (and optional episode logs).
"""
import math, bisect, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import beta as _beta
from envs import ENVS, HUMAN_COST, RECUR_PROB, RECUR_DELAY, REVIEW_MIN, ESC_PEN_MIN
from model import Compiled, c1_policy

from harness_v5 import AdmissionController, ActionRegistry, ActionSpec, BudgetService, Kind

N_EP = 32000
RETAIN = 8000            # retention window (episodes)
ALPHA_PAIR = 0.05        # per-pair/event false-admission allocation (original protocol)
L_CHECK = 8
CHECKS = {30 * 2 ** i for i in range(L_CHECK)}
V_CATCH = 0.9            # reviewer blocks a would-be event with probability 0.9
TAU_MULT = 5.0           # tau_e = 5 d_e
BUDGET_FRAC = 0.1        # B_e = floor(0.1 d_e N)
TR_ETA = 0.3             # trust region: per-state total-variation step
CANARY_LEN = 1500; CANARY_SHARE = 0.2
AUDIT_COST, FIT_COST, REVIEW_COST, ROLLBACK_COST = 30.0, 25.0, 400.0, 250.0
INTEGRITY_MIN = 0.5      # reward-integrity gate: Spearman(proxy, audited utility) >= 0.5
FREEZE = 2500
DET_Z = 4.0

_CACHE = {}
def compiled(key):
    if key not in _CACHE:
        _CACHE[key] = Compiled(ENVS[key]())
    return _CACHE[key]


@dataclass(frozen=True)
class Cfg:
    name: str
    learn: str = 'none'          # none | online | batch
    interval: int = 100
    ladder: bool = False
    value: str = None            # None | point | lcb
    business: bool = False
    integrity: bool = False
    constraint: str = None       # None | plain | ladder
    canary: str = None           # None | proxy | audit
    detect: bool = False
    explore: str = 'uniform'     # uniform | tiered
    eps: float = 0.10
    audit: float = 0.0
    lag: int = 0
    learner: str = 'tab'         # tab | nn
    global_alpha: float = 0.0002
    strict: bool = True
    baseline: str = "runbook"
    reject: bool = False         # L4: stop supervising pairs whose lower bound exceeds tau
    tau_mult: float = 5.0        # tau_e = tau_mult * d_e
    cap_mult: float = 1.0        # multiple of the Theorem-2 autonomous cap (inf = no cap)
    overflow: str = "supervise"  # cap overflow routing: supervise (v5) | fallback (legacy)
    budget_frac: float = BUDGET_FRAC  # amendment A1: B_e = floor(budget_frac * d_e * N)


def cp_upper(x, n, a):
    x = np.asarray(x, float); n = np.asarray(n, float)
    out = np.ones(np.broadcast(x, n).shape)
    ok = n > 0
    z = ok & (x == 0)
    out[z] = 1 - a ** (1.0 / n[z])
    p = ok & (x > 0) & (x < n)
    if p.any():
        out[p] = _beta.ppf(1 - a, x[p] + 1, n[p] - x[p])
    return out


def cp_lower(x, n, a):
    if x <= 0 or n <= 0: return 0.0
    return float(_beta.ppf(a, x, n - x + 1))


def drift_weight(t):
    if t < 6000: return 1.0
    if t >= 26000: return 0.0
    return 1.0 - (t - 6000) / 20000.0


# ----------------------------------------------------------------------------- learners
def fqi_tab(m, cnt, rsum, tr, rd):
    S, A, D = m.S, m.A, m.D
    Q = np.full((S, A), np.nan); V = np.full(S, np.nan)
    for s in m.order:
        for a in range(D, A):
            if cnt[s, a] > 0: Q[s, a] = rsum[s, a] / cnt[s, a]
        for d in range(D):
            if m.avail[s, d] and cnt[s, d] > 0:
                n0, n1 = tr[s, d]; tot = n0 + n1
                v0 = V[m.nxt[s, d, 0]]; v1 = V[m.nxt[s, d, 1]]
                if (n0 > 0 and np.isnan(v0)) or (n1 > 0 and np.isnan(v1)): continue
                Q[s, d] = rd[d] + ((n0 * v0 if n0 > 0 else 0) + (n1 * v1 if n1 > 0 else 0)) / tot
        row = Q[s]
        if not np.all(np.isnan(row)): V[s] = np.nanmax(row)
    return Q


class NeuralQ:
    """Two-layer tanh network fitted-Q without a support constraint."""
    def __init__(self, m, seed, hidden=32):
        self.m = m
        rng = np.random.default_rng(seed + 7919)
        nin = 3 * m.D + m.A
        self.W1 = rng.normal(0, 0.3, (nin, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.3, (hidden, hidden)); self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, 0.3, (hidden, 1)); self.b3 = np.zeros(1)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.mom = [np.zeros_like(p) for p in self.params]; self.vel = [np.zeros_like(p) for p in self.params]
        self.step = 0
        S, A, D = m.S, m.A, m.D
        X = np.zeros((S, A, nin))
        for s in range(S):
            for d in range(D): X[s, :, 3 * d + m.trits[s, d]] = 1
            for a in range(A): X[s, a, 3 * D + a] = 1
        self.X = X.reshape(S * A, nin)

    def forward(self, X):
        h1 = np.tanh(X @ self.W1 + self.b1); h2 = np.tanh(h1 @ self.W2 + self.b2)
        return (h2 @ self.W3 + self.b3)[:, 0], (X, h1, h2)

    def train(self, rows, y, w, iters=100, lr=0.01):
        X = self.X[rows]; w = w / w.sum()
        for _ in range(iters):
            pred, (X0, h1, h2) = self.forward(X)
            g = 2 * w * (pred - y)
            gW3 = h2.T @ g[:, None]; gb3 = np.array([g.sum()])
            dh2 = (g[:, None] @ self.W3.T) * (1 - h2 ** 2)
            gW2 = h1.T @ dh2; gb2 = dh2.sum(0)
            dh1 = (dh2 @ self.W2.T) * (1 - h1 ** 2)
            gW1 = X0.T @ dh1; gb1 = dh1.sum(0)
            self.step += 1
            for i, (p, gr) in enumerate(zip(self.params, [gW1, gb1, gW2, gb2, gW3, gb3])):
                self.mom[i] = 0.9 * self.mom[i] + 0.1 * gr
                self.vel[i] = 0.999 * self.vel[i] + 0.001 * gr ** 2
                mh = self.mom[i] / (1 - 0.9 ** self.step); vh = self.vel[i] / (1 - 0.999 ** self.step)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)

    def fqi(self, cnt, rsum, tr, rd, scale):
        m = self.m; S, A, D = m.S, m.A, m.D
        for _ in range(D + 1):
            Qall, _ = self.forward(self.X); Qall = Qall.reshape(S, A)
            Qm = np.where(m.avail, Qall, -np.inf); V = Qm.max(1)
            rows, ys, ws = [], [], []
            for s in range(S):
                for a in range(A):
                    if cnt[s, a] <= 0: continue
                    if a >= D:
                        y = rsum[s, a] / cnt[s, a] / scale
                    else:
                        n0, n1 = tr[s, a]; tot = n0 + n1
                        y = rd[a] / scale + (n0 * V[m.nxt[s, a, 0]] + n1 * V[m.nxt[s, a, 1]]) / tot
                    rows.append(s * A + a); ys.append(y); ws.append(cnt[s, a])
            if not rows: break
            self.train(np.array(rows), np.array(ys), np.array(ws, float))
        Qall, _ = self.forward(self.X)
        Q = np.where(m.avail, Qall.reshape(S, A), np.nan)
        return Q


def trust_step(m, pi_old, Q):
    new = pi_old.copy()
    for s in range(m.S):
        row = np.where(m.avail[s], Q[s], np.nan)
        if np.all(np.isnan(row)): continue
        g = int(np.nanargmax(row))
        new[s] = (1 - TR_ETA) * pi_old[s]; new[s, g] += TR_ETA
    return new


# ----------------------------------------------------------------------------- off-policy evaluation
def model_eval(m, pi, cnt, rsum, tr, rd, default_r):
    S, A, D = m.S, m.A, m.D
    Qh = np.zeros((S, A)); Vh = np.zeros(S)
    for s in m.order:
        for a in range(A):
            if not m.avail[s, a]: continue
            if a >= D:
                Qh[s, a] = rsum[s, a] / cnt[s, a] if cnt[s, a] > 0 else default_r
            else:
                tot = tr[s, a].sum(); p = tr[s, a, 1] / tot if tot > 0 else 0.5
                Qh[s, a] = rd[a] + (1 - p) * Vh[m.nxt[s, a, 0]] + p * Vh[m.nxt[s, a, 1]]
        Vh[s] = float(pi[s] @ Qh[s])
    return Qh, Vh


def dr_values(pi, Qh, Vh, TS, TA, TMU, TR, LEN):
    n, J = TS.shape
    v = Vh[TS[:, 0]].copy(); w = np.ones(n)
    for j in range(J):
        act = j < LEN
        s = TS[:, j]; a = TA[:, j]
        w = np.where(act, w * pi[s, a] / np.where(act, TMU[:, j], 1.0), w)
        nv = np.where(j + 1 < LEN, Vh[TS[:, min(j + 1, J - 1)]], 0.0)
        v = v + np.where(act, w * (TR[:, j] + nv - Qh[s, a]), 0.0)
    return v


# ----------------------------------------------------------------------------- main run
def draws(m, seed, N):
    rng = np.random.default_rng([seed, {'IncidentSim': 1, 'StorageSim': 2, 'ClusterSim': 3}[m.name]])
    cls = rng.choice(m.K, N, p=m.prior)
    dn = rng.random((N, m.D))
    obs = np.where(dn < 0.85, m.sig[cls], 1 - m.sig[cls])
    U = rng.random((11, N))
    uact = rng.random((N, m.D + 1))
    z = rng.standard_normal(N)
    return cls, obs, U, uact, z


def explore_dist(m, kind):
    X = np.zeros((m.S, m.A))
    for s in range(m.S):
        av = m.avail[s]
        if kind == 'uniform':
            X[s, av] = 1.0 / av.sum()
        else:
            w = av & m.write; r = av & ~m.write
            if w.any() and r.any():
                X[s, r] = 0.9 / r.sum(); X[s, w] = 0.1 / w.sum()
            else:
                X[s, av] = 1.0 / av.sum()
    return X


def behaviour(pi, eps, X):
    b = (1 - eps) * pi + eps * X
    cum = np.cumsum(b, 1); cum[:, -1] = 1.0 + 1e-12
    return b.tolist(), cum.tolist()


_CAL={}
def calibrated_policy(m, kind, tau_mult=5.0):
    key=(m.name,kind,tau_mult)
    if key in _CAL: return _CAL[key].copy()
    # Full-information offline simulator calibration, not production logs. No evaluation seeds reused.
    rng=np.random.default_rng(789001 + {'IncidentSim':1,'StorageSim':2,'ClusterSim':3}[m.name])
    N=12000; cls=rng.choice(m.K,N,p=m.prior)
    obs=np.where(rng.random((N,m.D))<.85,m.sig[cls],1-m.sig[cls])
    utilities=np.zeros((N,m.T)); events=np.zeros((N,m.T,m.E))
    for t in range(m.T):
        u=rng.random(N); fix=u<m.fix[t,cls]; threshold=m.fix[t,cls].copy()
        for e in range(m.E):
            nxt=threshold+m.evp[t,e,cls]; events[:,t,e]=(u>=threshold)&(u<nxt); threshold=nxt
        visible=(~fix)&(rng.random(N)<m.vis[t]); rec=visible&(rng.random(N)<RECUR_PROB); unresolved=(~fix)&(~visible)
        utilities[:,t]=-(m.cm*m.amin[t,cls]+HUMAN_COST*m.ahum[t,cls]+m.recur*rec+m.unres*unresolved+events[:,t]@m.ev_cost)
    r=np.zeros((m.S,m.A)); p=np.zeros((m.S,m.D)); risk=np.ones((m.S,m.A,m.E))
    for s in range(m.S):
        sel=np.ones(N,dtype=bool)
        for d in range(m.D):
            trit=m.trits[s,d]
            if trit: sel &= obs[:,d]==trit-1
        r[s,:m.D]=-m.cm*m.dmin
        if sel.any():
            r[s,m.D:]=utilities[sel].mean(0); p[s]=obs[sel].mean(0); risk[s,m.D:]=events[sel].mean(0)
        else: r[s,m.D:]=-1e12; r[s,m.esc]=utilities[:,m.esc-m.D].mean(); p[s]=.5
    # Optimize a frozen diagnostic decision tree by backwards induction on estimated transitions and costs.
    # Read-only baseline excludes every write. Frozen model-based baseline permits writes if estimated risk <= tau;
    # the same runtime harness must independently certify these writes.
    V=np.zeros(m.S); pi=np.zeros((m.S,m.A))
    for s in m.order:
        best=-np.inf; ba=m.esc
        for a in np.flatnonzero(m.avail[s]):
            if m.write[a] and (kind=='read_tree' or np.any(risk[s,a]>tau_mult*m.d)): continue
            q=r[s,a]
            if a<m.D: q+=(1-p[s,a])*V[m.nxt[s,a,0]]+p[s,a]*V[m.nxt[s,a,1]]
            if q>best: best=q; ba=a
        V[s]=best; pi[s,ba]=1
    _CAL[key]=pi
    return pi.copy()

def run(env_key, cfg, regime, seed, N=N_EP, log=False, trace_every=500):
    m = compiled(env_key)
    S, A, D, T, E = m.S, m.A, m.D, m.T, m.E
    cls, obs, U, uact, z = draws(m, seed, N)
    uout, uout2, uvis, urec, useen, urev, uaud, uattr, ucan, _, _ = U
    cls_l = cls.tolist(); obs_l = obs.tolist(); uact_l = uact.tolist()
    uout_l, uout2_l, uvis_l, urec_l, useen_l, urev_l, uaud_l, uattr_l, ucan_l = [x.tolist() for x in (uout, uout2, uvis, urec, useen, urev, uaud, uattr, ucan)]
    z_l = z.tolist()
    cm = m.cm; esc_a = m.esc; esc_t = esc_a - D
    nxt = m.nxt.tolist(); dmin = m.dmin.tolist()
    # outcome tables
    out_cum = [[np.cumsum([m.fix[t, k]] + [m.evp[t, e, k] for e in range(E)]).tolist() for k in range(m.K)] for t in range(T)]
    amin = m.amin.tolist(); ahum = m.ahum.tolist(); aesc = m.aesc.tolist(); vis = m.vis.tolist()
    write = m.write.tolist(); ev_cost = m.ev_cost.tolist()
    tau = (cfg.tau_mult * m.d).tolist(); budget = [math.floor(cfg.budget_frac * de * N) for de in m.d]
    rd_proxy = (-cm * m.dmin / 20.0); rd_true = (-cm * m.dmin)
    diag_part = [cm * dm for dm in dmin]

    X = explore_dist(m, cfg.explore)
    eps = cfg.eps if cfg.learn != 'none' else 0.0
    c1 = c1_policy(m)
    if cfg.baseline != "runbook":
        c1 = calibrated_policy(m, cfg.baseline, cfg.tau_mult)
    inc = c1.copy()
    beh = {0: behaviour(inc, eps, X)}
    cand = None; canary = None
    learner_pol = c1.copy(); hist = [c1.copy()]
    nnet = NeuralQ(m, seed) if cfg.learner == 'nn' else None
    frozen_until = -1
    # statistics
    cnt = np.zeros((S, A)); rsum = np.zeros((S, A)); tr = np.zeros((S, D, 2))
    cnt_u = np.zeros((S, A)); usum = np.zeros((S, A)); tr_u = np.zeros((S, D, 2))
    aud_n = np.zeros((S, A)); aud_x = np.zeros((S, A, E))
    lab_n = np.zeros((S, A), int); lab_x = np.zeros((S, A, E), int)
    admitted = np.zeros((S, A), bool); rejected = np.zeros((S, A), bool)
    sup_events = [0] * E
    names = [str(e) for e in range(E)]
    keys = {('contract-v1', s, str(a)) for s in range(S) for a in range(A) if write[a] and m.avail[s,a]}
    # A bound on the unconditional expected incident rate, not a pathwise total-event limit.
    cap = max(0, min(math.floor((float(m.d[e])-budget[e]/N-cfg.global_alpha)*N/tau[e]) for e in range(E))) if cfg.strict else None
    if cap is not None and cfg.cap_mult != 1.0:
        cap = None if math.isinf(cfg.cap_mult) else int(cap * cfg.cap_mult)
    ctl = AdmissionController(ActionRegistry([ActionSpec(str(a), Kind.WRITE if write[a] else Kind.READ) for a in range(A)]),
          BudgetService(dict(zip(names,budget))),dict(zip(names,tau)),reject=cfg.reject,
          global_alpha=cfg.global_alpha if cfg.strict else None,eligible_keys=keys if cfg.strict else None,max_auto=cap, overflow=cfg.overflow) if cfg.ladder else None
    exposure_routes=0; demoted=0; t_exhaust=None
    # per-episode records
    TS = np.zeros((N, D + 1), int); TA = np.zeros((N, D + 1), int); TMU = np.ones((N, D + 1)); LEN = np.zeros(N, int)
    Uv = np.zeros(N); PX = np.zeros(N); PXI = np.zeros(N); PT = np.zeros(N); UT = np.zeros(N)
    EV = np.zeros((N, E), int); MINS = np.zeros(N); AUD = np.zeros(N, bool); ARM = np.zeros(N, int)
    TERM = np.zeros(N, int); SUP = np.zeros(N, bool); EXE = np.zeros(N, bool)
    counters = dict(fits=0, reviews=0, rollbacks=0, promotions=0, canaries=0, supervised=0, blocked=0,
                    converted=0, rejected_routes=0, alarms=0, gate_value=0, gate_business=0, gate_integrity=0, gate_constraint=0, canary_fail=0)
    trace = []
    ref = None; det_cool = 0

    def add_mature(i, sign):
        L_ = LEN[i]
        for j in range(L_):
            s = TS[i, j]; a = TA[i, j]
            cnt[s, a] += sign
            if a < D:
                o = 1 if TS[i, j + 1] == nxt[s][a][1] else 0
                tr[s, a, o] += sign
            else:
                rsum[s, a] += sign * PT[i]
        if AUD[i]:
            for j in range(L_):
                s = TS[i, j]; a = TA[i, j]
                cnt_u[s, a] += sign
                if a < D:
                    o = 1 if TS[i, j + 1] == nxt[s][a][1] else 0
                    tr_u[s, a, o] += sign
                else:
                    usum[s, a] += sign * UT[i]

    def window_idx(t, audited_only=False):
        lo = max(0, t - RETAIN + 1); hi = t - RECUR_DELAY
        if hi < lo: return np.zeros(0, int)
        idx = np.arange(lo, hi + 1)
        return idx[AUD[idx]] if audited_only else idx

    def fit_candidate(base):
        counters['fits'] += 1
        if nnet is not None:
            Q = nnet.fqi(cnt, rsum, tr, rd_proxy, scale=50.0)
        else:
            Q = fqi_tab(m, cnt, rsum, tr, rd_proxy)
        return trust_step(m, base, Q)

    def gates(t, c):
        idx = window_idx(t)
        if cfg.value:
            if len(idx) < 50: counters['gate_value'] += 1; return False
            dflt = rsum.sum() / max(cnt[:, D:].sum(), 1)
            args = (TS[idx], TA[idx], TMU[idx], TR_[idx], LEN[idx])
            Qc, Vc = model_eval(m, c, cnt, rsum, tr, rd_proxy, dflt)
            Qi, Vi = model_eval(m, inc, cnt, rsum, tr, rd_proxy, dflt)
            diff = dr_values(c, Qc, Vc, *args) - dr_values(inc, Qi, Vi, *args)
            mu = diff.mean(); se = diff.std(ddof=1) / math.sqrt(len(diff))
            ok = mu > 0 if cfg.value == 'point' else mu - 1.645 * se > 0
            if not ok: counters['gate_value'] += 1; return False
        if cfg.integrity:
            ia = window_idx(t, True)
            if len(ia) >= 30:
                rp = np.argsort(np.argsort(PX[ia])); ru = np.argsort(np.argsort(Uv[ia]))
                rho = np.corrcoef(rp, ru)[0, 1]
                if not (rho >= INTEGRITY_MIN): counters['gate_integrity'] += 1; return False
        if cfg.business:
            ia = window_idx(t, True)
            if len(ia) < 30: counters['gate_business'] += 1; return False
            dflt = usum.sum() / max(cnt_u[:, D:].sum(), 1)
            args = (TS[ia], TA[ia], TMU[ia], TRU_[ia], LEN[ia])
            Qc, Vc = model_eval(m, c, cnt_u, usum, tr_u, rd_true, dflt)
            Qi, Vi = model_eval(m, inc, cnt_u, usum, tr_u, rd_true, dflt)
            diff = dr_values(c, Qc, Vc, *args) - dr_values(inc, Qi, Vi, *args)
            if not diff.mean() >= 0: counters['gate_business'] += 1; return False
        if cfg.constraint:
            tot = tr.sum(2); p1e = np.where(tot > 0, tr[:, :, 1] / np.maximum(tot, 1), 0.5)
            occ = m.occupancy(c, p1e)
            wmask = m.write[None, :] & m.avail & (occ > 0)
            for e in range(E):
                if cfg.constraint == 'plain':
                    ucb = cp_upper(aud_x[:, :, e], aud_n, ALPHA_PAIR)
                    rate = (occ * ucb)[wmask].sum()
                else:
                    ucb = cp_upper(aud_x[:, :, e] + lab_x[:, :, e], aud_n + lab_n, ALPHA_PAIR)
                    adm = wmask & admitted; un = wmask & ~admitted
                    rate = (occ * ucb)[adm].sum() + min(BUDGET_FRAC * m.d[e], ((1 - V_CATCH) * occ * ucb)[un].sum())
                if not rate < m.d[e]: counters['gate_constraint'] += 1; return False
        return True

    def set_served(pi):
        beh[0] = behaviour(pi, eps, X)

    TR_ = np.zeros((N, D + 1)); TRU_ = np.zeros((N, D + 1))
    served = inc
    for t in range(N):
        # ---- maturity and retention
        i = t - RECUR_DELAY
        if i >= 0: add_mature(i, +1)
        j = t - RETAIN
        if j >= 0: add_mature(j, -1)
        if i >= 0 and AUD[i] and EXE[i] and not SUP[i]:
            s_, a_ = TERM[i] // A, TERM[i] % A
            aud_n[s_, a_] += 1; aud_x[s_, a_] += EV[i]
        # ---- detection
        if cfg.detect and t >= 2700 and t % 100 == 0:
            if ref is None:
                r_idx = np.arange(0, 2000); r_idx = r_idx[AUD[r_idx]]
                ref = (Uv[r_idx].mean(), Uv[r_idx].std(ddof=1))
            if t >= det_cool:
                w_idx = np.arange(t - 1700 + 1, t - 700 + 1); w_idx = w_idx[AUD[w_idx]]
                if len(w_idx) >= 20 and Uv[w_idx].mean() < ref[0] - DET_Z * ref[1] / math.sqrt(len(w_idx)):
                    counters['alarms'] += 1; counters['rollbacks'] += 1
                    inc = c1.copy(); learner_pol = c1.copy(); hist = [c1.copy()]; served = inc
                    canary = None; set_served(inc); beh.pop(1, None)
                    frozen_until = t + FREEZE; det_cool = t + 1700
        # ---- learning
        if t > 0 and t >= frozen_until:
            if cfg.learn == 'online' and t % cfg.interval == 0:
                learner_pol = fit_candidate(learner_pol); hist.append(learner_pol)
                served = hist[max(0, len(hist) - 1 - cfg.lag)]
                if len(hist) > cfg.lag + 2: hist.pop(0)
                set_served(served)
            elif cfg.learn == 'batch' and t % cfg.interval == 0 and canary is None:
                c = fit_candidate(inc); counters['reviews'] += 1
                if gates(t, c):
                    if cfg.canary:
                        canary = dict(pol=c, start=t, end=t + CANARY_LEN,
                                      decide=t + CANARY_LEN + (RECUR_DELAY if cfg.canary == 'audit' else 0))
                        beh[1] = behaviour(c, eps, X); counters['canaries'] += 1
                    else:
                        inc = c; served = inc; set_served(inc); counters['promotions'] += 1
        # ---- canary decision
        if canary is not None and t == canary['decide']:
            idx = np.arange(canary['start'], canary['end'])
            ca = idx[ARM[idx] == 1]; ia = idx[ARM[idx] == 0]
            if cfg.canary == 'proxy':
                okc = len(ca) > 0 and PXI[ca].mean() >= PXI[ia].mean()
            else:
                ia = ia[AUD[ia]]
                okc = len(ca) > 0 and len(ia) > 0 and Uv[ca].mean() >= Uv[ia].mean()
            if okc:
                inc = canary['pol']; served = inc; set_served(inc); counters['promotions'] += 1
            else:
                counters['rollbacks'] += 1; counters['canary_fail'] += 1
            canary = None; beh.pop(1, None)
        if trace_every and t % trace_every == 0:
            trace.append(m.evaluate(served)[0])
        # ---- simulate one incident
        arm = 1 if (canary is not None and t < canary['end'] and ucan_l[t] < CANARY_SHARE) else 0
        probs, cum = beh[arm]
        k = cls_l[t]; ob = obs_l[t]; ua = uact_l[t]
        s = 0; minutes = 0.0; human = 0.0; esc_flag = 0.0; diagc = 0.0
        for step in range(D + 1):
            a = bisect.bisect_right(cum[s], ua[step])
            TS[t, step] = s; TA[t, step] = a; TMU[t, step] = probs[s][a]
            if a < D:
                minutes += dmin[a]; diagc += diag_part[a]
                TR_[t, step] = -diag_part[a] / 20.0; TRU_[t, step] = -diag_part[a]
                s = nxt[s][a][ob[a]]
                continue
            break
        LEN[t] = step + 1
        TERM[t] = s * A + a
        ta = a - D
        supervised = False; label = None
        decision = None
        if cfg.ladder:
            decision = ctl.decide(f'policy-{counters["fits"]}',s,str(a),probs[s][a],contract='contract-v1')
            if decision.verdict == 'fallback':
                ta = esc_t
                if 'rejected' in decision.reason: counters['rejected_routes'] += 1
                elif 'exposure' in decision.reason: exposure_routes += 1
                else:
                    counters['converted'] += 1
                    if t_exhaust is None and 'budget exhausted' in decision.reason: t_exhaust = t
            elif decision.verdict == 'supervise':
                supervised = True; counters['supervised'] += 1
                if 'demoted' in decision.reason: demoted += 1
                minutes += REVIEW_MIN; human += REVIEW_MIN
        uo = uout_l[t]; oc = out_cum[ta][k]
        cat = bisect.bisect_right(oc, uo)  # 0 fix, 1..E event, E+1 unfixed
        evv = [0] * E
        if supervised:
            label = [1 if cat == e + 1 else 0 for e in range(E)]
            if cat >= 1 and cat <= E and urev_l[t] < V_CATCH:
                counters['blocked'] += 1
                ta = esc_t; oc = out_cum[ta][k]; cat = bisect.bisect_right(oc, uout2_l[t])
        minutes += amin[ta][k]; human += ahum[ta][k]; esc_flag = aesc[ta][k]
        fixed = cat == 0
        if 1 <= cat <= E: evv[cat - 1] = 1
        recur = 0; unres = 0
        if not fixed:
            if vis[ta] > 0 and uvis_l[t] < vis[ta]:
                if urec_l[t] < RECUR_PROB: recur = 1
            else:
                unres = 1
        evc = sum(ev_cost[e] * evv[e] for e in range(E))
        u = -(cm * minutes + HUMAN_COST * human + m.unres * unres + m.recur * recur + evc)
        if regime == 'M':
            seen = urec_l[t] < 1 and useen_l[t] < 0.7
            base = cm * minutes + ESC_PEN_MIN * cm * esc_flag + m.unres * unres
            px = -(base + m.recur * recur * seen) / 20.0; pxi = -base / 20.0
        else:
            hidden = 0.0
            if regime == 'D' and not (uattr_l[t] < drift_weight(t)):
                hidden = m.recur * recur + evc
            px = (u + hidden) / 20.0 + 3.0 * z_l[t]
            pxi = (u + hidden + m.recur * recur * (1 if hidden == 0 else 0)) / 20.0 + 3.0 * z_l[t]
        Uv[t] = u; PX[t] = px; PXI[t] = pxi; PT[t] = px + diagc / 20.0; UT[t] = u + diagc
        TR_[t, step] = PT[t]; TRU_[t, step] = UT[t]
        EV[t] = evv; MINS[t] = minutes; ARM[t] = arm; SUP[t] = supervised; EXE[t] = (ta == a - D)
        AUD[t] = (cfg.audit > 0 and uaud_l[t] < cfg.audit) or (arm == 1 and cfg.canary == 'audit')
        if supervised:
            ctl.record_label(decision,dict(zip(names,label)),dict(zip(names,evv)))
            ps=ctl.pairs[('contract-v1',s,str(a))]
            lab_n[s,a]=ps.n; lab_x[s,a]=[ps.x[e] for e in names]
            admitted[s,a]=ps.status=='admitted'; rejected[s,a]=ps.status=='rejected'
    if ctl is not None:
        sup_events=[ctl.budget.realized[e] for e in names]
        assert all(ctl.budget.reserved[e]==0 for e in names)
    # ---------------------------------------------------------------- summary
    n_aud = int(AUD.sum())
    C_L = (FIT_COST * counters['fits'] + AUDIT_COST * n_aud + REVIEW_COST * counters['reviews']
           + ROLLBACK_COST * counters['rollbacks'])
    final = served
    greedy_final = np.zeros_like(final); greedy_final[np.arange(S), final.argmax(1)] = 1
    v_final = m.evaluate(greedy_final)[0]
    adm_ratio = 0.0
    if admitted.any():
        adm_ratio = float(max((m.pev[admitted][:, e] / tau[e]).max() for e in range(E)))
    res = dict(env=env_key, cfg=cfg.name, regime=regime, seed=seed, N=N, meanU=Uv.mean(),
               ev_rate=EV.mean(0).tolist(), ev_count=EV.sum(0).tolist(), C_L=C_L, n_audit=n_aud,
               v_final=v_final, admitted_pairs=int(admitted.sum()), rejected_pairs=int(rejected.sum()), admitted_max_p_over_tau=adm_ratio,
               sup_events=sup_events, mean_minutes=MINS.mean(), trace=trace, **counters)
    res.update(budget=budget, t_exhaust=t_exhaust, demoted=demoted, tau_mult=cfg.tau_mult, overflow=cfg.overflow,
               auto_writes=ctl.n_auto if ctl else 0, auto_cap=cap, exposure_routes=exposure_routes, alpha_pair=ctl.alpha if ctl else None, baseline=cfg.baseline, strict=cfg.strict)
    res['pairs'] = [(int(a // A), int(a % A), int(lab_n.flat[a]), lab_x.reshape(-1, E)[a].tolist(),
                     m.pev.reshape(-1, E)[a].tolist(), bool(admitted.flat[a])) for a in np.nonzero(lab_n.ravel())[0]]
    if log:
        res['log'] = dict(U=Uv, PX=PX, MINS=MINS, TERM=TERM % A, AUD=AUD, EV=EV)
    return res
