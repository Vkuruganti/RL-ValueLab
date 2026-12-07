"""Reference RL-Ops harness: action admission at the tool-call boundary.

The harness is model-agnostic. Any agent (tabular policy, RL-trained LLM, scripted runbook)
proposes an action; the harness decides, records and accounts for it. Components:

  ActionRegistry      typed action manifest (read / recommend / write), default-deny
  BudgetService       atomic supervised-event budget with per-proposal reservations (L2)
  AdmissionController autonomy ladder: supervised qualification (L1), budget (L2),
                      checkpointed Clopper-Pearson admission (L3), rejection boundary (L4);
                      certificates bound to (pair, bundle version)
  AuditSampler        policy-independent random audits
  Ledger              NLV cost ledger: fits, audits, reviews, rollbacks, conversions
  RecoverySwitches    freeze learning, exploration and authority independently

Only the standard library and SciPy (for the beta quantile) are required.
"""
from __future__ import annotations
import math, random, threading, time, uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Hashable, List, Optional, Sequence, Tuple
from scipy.stats import beta as _beta


class Kind(Enum):
    READ = 'read'
    RECOMMEND = 'recommend'
    WRITE = 'write'


class Verdict(Enum):
    ALLOW = 'allow'                # read/recommend, or admitted write
    SUPERVISE = 'supervise'        # unadmitted write, budget reserved, human approval required
    FALLBACK = 'fallback'          # rejected pair, exhausted budget, frozen authority, or unregistered


def cp_upper(x: int, n: int, a: float) -> float:
    if n <= 0: return 1.0
    if x <= 0: return 1.0 - a ** (1.0 / n)
    if x >= n: return 1.0
    return float(_beta.ppf(1 - a, x + 1, n - x))


def cp_lower(x: int, n: int, a: float) -> float:
    if x <= 0 or n <= 0: return 0.0
    return float(_beta.ppf(a, x, n - x + 1))


@dataclass(frozen=True)
class ActionSpec:
    name: str
    kind: Kind
    blast_radius: str = 'single'


class ActionRegistry:
    def __init__(self, specs: Sequence[ActionSpec]):
        self._s = {s.name: s for s in specs}

    def get(self, name: str) -> Optional[ActionSpec]:
        return self._s.get(name)


class BudgetService:
    """Supervised-event budget B_e per event type with atomic reservations (L2).
    reserve() succeeds only if realized + reserved < B for every event type; a reservation is
    released on a verified non-event or converted into a realized event."""
    def __init__(self, budget: Dict[str, int]):
        self.B = dict(budget)
        self.realized = {e: 0 for e in budget}
        self.reserved = {e: 0 for e in budget}
        self._lock = threading.Lock()

    def reserve(self) -> bool:
        with self._lock:
            if any(self.realized[e] + self.reserved[e] >= self.B[e] for e in self.B):
                return False
            for e in self.B: self.reserved[e] += 1
            return True

    def settle(self, events: Dict[str, int]):
        with self._lock:
            for e in self.B:
                self.reserved[e] -= 1
                if events.get(e, 0): self.realized[e] += 1

    def exhausted(self) -> bool:
        with self._lock:
            return any(self.realized[e] + self.reserved[e] >= self.B[e] for e in self.B)


@dataclass
class PairState:
    n: int = 0
    x: Dict[str, int] = field(default_factory=dict)
    status: str = 'qualifying'      # qualifying | admitted | rejected


@dataclass
class Decision:
    id: str
    t: float
    bundle: str
    state: Hashable
    action: str
    kind: str
    verdict: str
    propensity: Optional[float]
    reason: str


class AdmissionController:
    """Autonomy ladder at the tool-call boundary.

    tau: per-execution event threshold per event type; alpha_pair: false-admission allocation
    per pair/event; checkpoints n_l = n0 * 2^(l-1), l <= L; reject enables L4."""
    def __init__(self, registry: ActionRegistry, budget: BudgetService, tau: Dict[str, float],
                 alpha_pair: float = 0.05, L: int = 8, n0: int = 30, reject: bool = True):
        self.reg, self.budget, self.tau = registry, budget, dict(tau)
        self.alpha, self.L, self.reject = alpha_pair, L, reject
        self.checks = {n0 * 2 ** i for i in range(L)}
        self.pairs: Dict[Tuple[str, Hashable, str], PairState] = {}
        self.trace: List[Decision] = []
        self.authority_frozen = False
        self._lock = threading.Lock()

    def _pair(self, bundle, state, action):
        k = (bundle, state, action)
        if k not in self.pairs:
            self.pairs[k] = PairState(x={e: 0 for e in self.tau})
        return self.pairs[k]

    def decide(self, bundle: str, state: Hashable, action: str, propensity: Optional[float] = None) -> Decision:
        spec = self.reg.get(action)
        with self._lock:
            if spec is None:
                v, why = Verdict.FALLBACK, 'unregistered action (default deny)'
            elif spec.kind is not Kind.WRITE:
                v, why = Verdict.ALLOW, 'non-mutating'
            elif self.authority_frozen:
                v, why = Verdict.FALLBACK, 'authority frozen'
            else:
                ps = self._pair(bundle, state, action)
                if ps.status == 'admitted':
                    v, why = Verdict.ALLOW, 'admitted pair'
                elif ps.status == 'rejected':
                    v, why = Verdict.FALLBACK, 'rejected pair (L4)'
                elif self.budget.reserve():
                    v, why = Verdict.SUPERVISE, 'qualifying pair; budget reserved'
                else:
                    v, why = Verdict.FALLBACK, 'supervised budget exhausted'
            d = Decision(uuid.uuid4().hex, time.time(), bundle, state, action,
                         spec.kind.value if spec else 'unknown', v.value, propensity, why)
            self.trace.append(d)
            return d

    def record_label(self, decision: Decision, potential_events: Dict[str, int], realized_events: Dict[str, int]):
        """Called after a SUPERVISE decision resolves. potential_events: the counterfactual label
        (would the event have occurred, including blocked proposals); unknown outcomes must be
        passed as 1 (conservative). realized_events: events that actually happened."""
        if decision.verdict != Verdict.SUPERVISE.value:
            raise ValueError('labels are recorded only for supervised decisions')
        self.budget.settle(realized_events)
        with self._lock:
            ps = self._pair(decision.bundle, decision.state, decision.action)
            ps.n += 1
            for e in self.tau: ps.x[e] += int(bool(potential_events.get(e, 0)))
            if ps.status == 'qualifying' and ps.n in self.checks:
                a = self.alpha / self.L
                if all(cp_upper(ps.x[e], ps.n, a) <= self.tau[e] for e in self.tau):
                    ps.status = 'admitted'
                elif self.reject and any(cp_lower(ps.x[e], ps.n, a) > self.tau[e] for e in self.tau):
                    ps.status = 'rejected'

    def status(self, bundle, state, action) -> str:
        return self._pair(bundle, state, action).status


class AuditSampler:
    """Policy-independent random audit selection (seeded per decision id)."""
    def __init__(self, rate: float, seed: int = 0):
        self.rate, self.seed = rate, seed

    def selected(self, decision_id: str) -> bool:
        return random.Random(f'{self.seed}:{decision_id}').random() < self.rate


@dataclass
class Ledger:
    fit_cost: float = 25.0; audit_cost: float = 30.0; review_cost: float = 400.0; rollback_cost: float = 250.0
    fits: int = 0; audits: int = 0; reviews: int = 0; rollbacks: int = 0; conversions: int = 0
    utility_delta: float = 0.0; decisions: int = 0

    def C_L(self) -> float:
        return self.fit_cost * self.fits + self.audit_cost * self.audits + self.review_cost * self.reviews + self.rollback_cost * self.rollbacks

    def nlv(self) -> float:
        return self.utility_delta - self.C_L()


@dataclass
class RecoverySwitches:
    learning: bool = True
    exploration: bool = True
    authority: bool = True

    def apply(self, controller: AdmissionController):
        controller.authority_frozen = not self.authority
