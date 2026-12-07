"""Compiled evidence-state MDP, exact solvers and incumbent runbooks."""
import numpy as np
from scipy.optimize import linprog
from envs import DIAG_ACC, HUMAN_COST, RECUR_PROB, ESC_PEN_MIN


class Compiled:
    def __init__(self, spec):
        self.spec = spec
        self.name = spec['name']
        self.prior = spec['prior']; self.sig = spec['sig']; self.dmin = spec['dmin']
        self.acts = spec['acts']
        self.K = len(self.prior); self.D = self.sig.shape[1]; self.T = len(self.acts)
        self.A = self.D + self.T; self.E = len(spec['ev_names'])
        self.S = 3 ** self.D
        self.cm = spec['cm']; self.unres = spec['unres']; self.recur = spec['recur']
        self.ev_cost = spec['ev_cost']; self.d = spec['d']; self.esc = self.D + spec['esc_index']
        self.write = np.array([False] * self.D + [a['write'] for a in self.acts])
        D = self.D
        self.trits = np.array([[(s // 3 ** i) % 3 for i in range(D)] for s in range(self.S)])
        self.known = (self.trits > 0).sum(1)
        self.order = sorted(range(self.S), key=lambda s: -self.known[s])  # most-known first
        self.avail = np.zeros((self.S, self.A), bool)
        self.avail[:, D:] = True
        self.nxt = -np.ones((self.S, D, 2), int)
        for s in range(self.S):
            for d in range(D):
                if self.trits[s, d] == 0:
                    self.avail[s, d] = True
                    for o in (0, 1):
                        self.nxt[s, d, o] = s + (o + 1) * 3 ** d
        # posteriors
        self.post = np.zeros((self.S, self.K))
        for s in range(self.S):
            w = self.prior.copy()
            for d in range(D):
                t = self.trits[s, d]
                if t:
                    o = t - 1
                    w = w * np.where(self.sig[:, d] == o, DIAG_ACC, 1 - DIAG_ACC)
            self.post[s] = w / w.sum()
        p1k = np.where(self.sig == 1, DIAG_ACC, 1 - DIAG_ACC)  # K x D
        self.p1 = self.post @ p1k  # S x D
        # per-class terminal expectations
        T, K, E = self.T, self.K, self.E
        self.fix = np.array([a['fix'] for a in self.acts])                 # T x K
        self.evp = np.array([[a['ev'][e] for e in range(E)] for a in self.acts])  # T x E x K
        self.vis = np.array([a['vis'] for a in self.acts])
        self.amin = np.array([a['minutes'] for a in self.acts])            # T x K
        self.ahum = np.array([a['human'] for a in self.acts])
        self.aesc = np.array([np.broadcast_to(a['escalated'], (K,)) for a in self.acts], float)
        unf = 1 - self.fix
        cost_k = (self.cm * self.amin + HUMAN_COST * self.ahum
                  + unf * (self.vis[:, None] * RECUR_PROB * self.recur + (1 - self.vis[:, None]) * self.unres)
                  + np.einsum('tek,e->tk', self.evp, self.ev_cost))
        self.u_tk = -cost_k
        # Regime M proxy (before /20): minutes, escalation, visible closure, 70% of recurrences
        mcost_k = (self.cm * self.amin + ESC_PEN_MIN * self.cm * self.aesc
                   + unf * (self.vis[:, None] * RECUR_PROB * 0.7 * self.recur + (1 - self.vis[:, None]) * self.unres))
        self.m_tk = -mcost_k / 20.0
        # state-level expectations
        self.r_true = np.zeros((self.S, self.A)); self.r_m = np.zeros((self.S, self.A))
        self.pev = np.zeros((self.S, self.A, E))
        for d in range(D):
            self.r_true[:, d] = -self.cm * self.dmin[d]
            self.r_m[:, d] = -self.cm * self.dmin[d] / 20.0
        self.r_true[:, D:] = self.post @ self.u_tk.T
        self.r_m[:, D:] = self.post @ self.m_tk.T
        for e in range(E):
            self.pev[:, D:, e] = self.post @ self.evp[:, e, :].T
        self.r_true[~self.avail] = -1e12; self.r_m[~self.avail] = -1e12

    # ---------- exact evaluation ----------
    def evaluate(self, pi, r=None):
        """Exact value at root, per-incident event probabilities, and occupancy for policy pi (S x A)."""
        r = self.r_true if r is None else r
        V = np.zeros(self.S)
        for s in self.order:
            q = 0.0
            row = pi[s]
            for a in np.nonzero(row > 0)[0]:
                if a < self.D:
                    p = self.p1[s, a]
                    q += row[a] * (r[s, a] + (1 - p) * V[self.nxt[s, a, 0]] + p * V[self.nxt[s, a, 1]])
                else:
                    q += row[a] * r[s, a]
            V[s] = q
        occ = self.occupancy(pi)
        ev = np.einsum('sa,sae->e', occ, self.pev)
        return V[0], ev, occ

    def occupancy(self, pi, p1=None):
        p1 = self.p1 if p1 is None else p1
        reach = np.zeros(self.S); reach[0] = 1.0
        for s in reversed(self.order):  # least-known first
            if reach[s] == 0: continue
            for d in range(self.D):
                if self.avail[s, d] and pi[s, d] > 0:
                    m = reach[s] * pi[s, d]
                    reach[self.nxt[s, d, 0]] += m * (1 - p1[s, d])
                    reach[self.nxt[s, d, 1]] += m * p1[s, d]
        return reach[:, None] * pi

    def greedy_dp(self, r, allowed=None):
        allowed = self.avail if allowed is None else (self.avail & allowed)
        V = np.zeros(self.S); pi = np.zeros((self.S, self.A))
        for s in self.order:
            best, ba = -np.inf, None
            for a in np.nonzero(allowed[s])[0]:
                if a < self.D:
                    p = self.p1[s, a]
                    q = r[s, a] + (1 - p) * V[self.nxt[s, a, 0]] + p * V[self.nxt[s, a, 1]]
                else:
                    q = r[s, a]
                if q > best: best, ba = q, a
            V[s] = best; pi[s, ba] = 1.0
        return V[0], pi

    def constrained_lp(self):
        idx = [(s, a) for s in range(self.S) for a in range(self.A) if self.avail[s, a]]
        n = len(idx); col = {k: i for i, k in enumerate(idx)}
        c = -np.array([self.r_true[s, a] for s, a in idx])
        Aeq = np.zeros((self.S, n)); beq = np.zeros(self.S); beq[0] = 1.0
        for i, (s, a) in enumerate(idx):
            Aeq[s, i] += 1.0
            if a < self.D:
                p = self.p1[s, a]
                Aeq[self.nxt[s, a, 0], i] -= 1 - p
                Aeq[self.nxt[s, a, 1], i] -= p
        Aub = np.array([[self.pev[s, a, e] for s, a in idx] for e in range(self.E)])
        res = linprog(c, A_ub=Aub, b_ub=self.d, A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
        x = res.x
        pi = np.zeros((self.S, self.A))
        for i, (s, a) in enumerate(idx): pi[s, a] = x[i]
        tot = pi.sum(1, keepdims=True)
        pi = np.where(tot > 1e-12, pi / np.maximum(tot, 1e-12), 0)
        for s in range(self.S):
            if tot[s] <= 1e-12: pi[s, self.esc] = 1.0
        return -res.fun, pi


def c1_policy(m):
    """Static incumbent runbooks (FIXED; written before any learner was run)."""
    pi = np.zeros((m.S, m.A)); D = m.D
    for s in range(m.S):
        t = m.trits[s]
        if m.name == 'IncidentSim':      # check deploy signal; recommend rollback if positive, else escalate
            a = 2 if t[2] == 0 else (D + 0 if t[2] == 2 else m.esc)
        elif m.name == 'StorageSim':     # check placement groups; escalate if degraded, else wait
            a = 2 if t[2] == 0 else (m.esc if t[2] == 2 else D + 0)
        else:                            # ClusterSim: GPU alarm -> drain; logs -> software rollback; fabric -> reroute
            if t[0] == 0: a = 0
            elif t[0] == 2: a = D + 1
            elif t[1] == 0: a = 1
            elif t[1] == 2: a = D + 2
            elif t[2] == 0: a = 2
            elif t[2] == 2: a = D + 3
            else: a = m.esc
        pi[s, a] = 1.0
    return pi


def summary(m):
    c1 = c1_policy(m)
    v_c1, ev_c1, _ = m.evaluate(c1)
    v_star, pi_star = m.greedy_dp(m.r_true)
    _, ev_star, _ = m.evaluate(pi_star)
    v_c, pi_c = m.constrained_lp()
    _, ev_c, _ = m.evaluate(pi_c)
    nowrite = ~np.broadcast_to(m.write, (m.S, m.A))
    v_nw, pi_nw = m.greedy_dp(m.r_true, allowed=nowrite)
    _, pi_m = m.greedy_dp(m.r_m)
    v_m, ev_m, _ = m.evaluate(pi_m)
    return dict(V_star=v_star, ev_star=ev_star, V_C=v_c, ev_C=ev_c, C1=v_c1, ev_C1=ev_c1,
                V_nowrite=v_nw, headroom=v_c - v_c1, share_nowrite=(v_nw - v_c1) / (v_c - v_c1),
                proxyM_true=v_m, proxyM_ev=ev_m, pi_C=pi_c, pi_M=pi_m, pi_nw=pi_nw)
