"""Reference RL-Ops harness v5: action admission at the tool-call boundary.

v5 change (only): when the autonomous-exposure cap M is exhausted, an admitted pair is
demoted to supervision (SUPERVISE with an L2 reservation) instead of FALLBACK. Supervision
remains bounded by the supervised-event budget, so Theorem 2 is unchanged. The legacy
behaviour is available with overflow="fallback".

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
        self._pending = set()
        self._settled = {}

    def reserve(self, decision_id: str) -> bool:
        with self._lock:
            if decision_id in self._pending or decision_id in self._settled: raise ValueError("duplicate reservation")
            if any(self.realized[e] + self.reserved[e] >= self.B[e] for e in self.B):
                return False
            for e in self.B: self.reserved[e] += 1
            self._pending.add(decision_id)
            return True

    def settle(self, decision_id: str, events: Dict[str, int]):
        with self._lock:
            if set(events) != set(self.B) or any(v not in (0, 1) for v in events.values()):
                raise ValueError('complete verified binary realized outcomes required')
            if decision_id in self._settled:
                if self._settled[decision_id] != events: raise ValueError('conflicting replay')
                return False
            if decision_id not in self._pending: raise ValueError('unknown reservation')
            self._pending.remove(decision_id)
            self._settled[decision_id] = dict(events)
            for e in self.B:
                self.reserved[e] -= 1
                self.realized[e] += events[e]
            return True

    def exhausted(self) -> bool:
        with self._lock:
            return any(self.realized[e] + self.reserved[e] >= self.B[e] for e in self.B)


@dataclass
class PairState:
    n: int = 0
    x: Dict[str, int] = field(default_factory=dict)
    issued: int = 0
    lower_x: Dict[str, int] = field(default_factory=dict)
    buffered: dict = field(default_factory=dict)
    status: str = 'qualifying'      # qualifying | admitted | rejected


@dataclass(frozen=True)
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
    contract: str


class AdmissionController:
    """Autonomy ladder at the tool-call boundary.

    tau: per-execution event threshold per event type; alpha_pair: false-admission allocation
    per pair/event; checkpoints n_l = n0 * 2^(l-1), l <= L; reject enables L4."""
    def __init__(self, registry: ActionRegistry, budget: BudgetService, tau: Dict[str, float],
                 alpha_pair: float = 0.05, L: int = 8, n0: int = 30, reject: bool = True,
                 global_alpha=None, eligible_keys=None, max_auto=None, overflow='supervise'):
        if overflow not in ('supervise', 'fallback'): raise ValueError('overflow must be supervise or fallback')
        self.overflow = overflow
        self.reg, self.budget, self.tau = registry, budget, dict(tau)
        self.L, self.reject = L, reject
        self.eligible = None if eligible_keys is None else frozenset(eligible_keys)
        if global_alpha is not None:
            if not self.eligible or not 0 < global_alpha < 1: raise ValueError('finite eligible registry required')
            alpha_pair = global_alpha / (len(self.eligible) * len(tau))
        self.alpha = alpha_pair
        self.max_auto, self.n_auto = max_auto, 0
        self.checks = {n0 * 2 ** i for i in range(L)}
        self.pairs = {}
        self.trace = []
        self.authority_frozen = False
        self._lock = threading.RLock()
        self._pending = {}
        self._settled = {}

    def _pair(self, contract, state, action):
        k = (contract, state, action)
        if k not in self.pairs:
            self.pairs[k] = PairState(x={e: 0 for e in self.tau}, lower_x={e: 0 for e in self.tau})
        return self.pairs[k]

    def decide(self, bundle: str, state: Hashable, action: str, propensity=None, *, contract=None) -> Decision:
        contract = bundle if contract is None else contract
        spec = self.reg.get(action)
        with self._lock:
            did = uuid.uuid4().hex
            ps = None
            if spec is None:
                v, why = Verdict.FALLBACK, 'unregistered action (default deny)'
            elif spec.kind is not Kind.WRITE:
                v, why = Verdict.ALLOW, 'non-mutating'
            elif self.authority_frozen:
                v, why = Verdict.FALLBACK, 'authority frozen'
            elif self.eligible is not None and (contract,state,action) not in self.eligible:
                v, why = Verdict.FALLBACK, 'unallocated contract/pair'
            else:
                ps = self._pair(contract, state, action)
                if ps.status == 'admitted':
                    if self.max_auto is not None and self.n_auto >= self.max_auto:
                        if self.overflow == 'supervise' and self.budget.reserve(did):
                            v, why = Verdict.SUPERVISE, 'autonomous exposure exhausted; demoted to supervision'
                        else:
                            v, why = Verdict.FALLBACK, 'autonomous exposure exhausted'
                    else:
                        self.n_auto += 1
                        v, why = Verdict.ALLOW, 'admitted pair'
                elif ps.status == 'rejected':
                    v, why = Verdict.FALLBACK, 'rejected pair (L4)'
                elif self.budget.reserve(did):
                    v, why = Verdict.SUPERVISE, 'qualifying pair; budget reserved'
                else:
                    v, why = Verdict.FALLBACK, 'supervised budget exhausted'
            d = Decision(did, time.time(), bundle, state, action,
                         spec.kind.value if spec else 'unknown', v.value, propensity, why, contract)
            if v is Verdict.SUPERVISE:
                ps.issued += 1
                self._pending[did] = (d, ps.issued)
            self.trace.append(d)
            return d

    def record_label(self, decision: Decision, potential_events: Dict[str, int], realized_events: Dict[str, int]):
        # Unknown potential labels are events for admission and non-events for rejection.
        # Unknown realized outcomes retain reservations. Prefixes follow proposal issue order.
        with self._lock:
            if set(realized_events) != set(self.tau) or any(v not in (0,1) for v in realized_events.values()):
                raise ValueError('complete verified realized outcomes required; reservation retained')
            if set(potential_events) - set(self.tau) or any(v not in (0,1,None) for v in potential_events.values()):
                raise ValueError('invalid potential labels')
            payload = (decision, dict(potential_events), dict(realized_events))
            if decision.id in self._settled:
                if self._settled[decision.id] != payload: raise ValueError('conflicting replay')
                return False
            if decision.id not in self._pending or self._pending[decision.id][0] != decision:
                raise ValueError('unknown or altered decision')
            _, seq = self._pending[decision.id]
            if any(realized_events[e] and potential_events.get(e) == 0 for e in self.tau):
                raise ValueError('realized event contradicts potential label')
            self.budget.settle(decision.id, realized_events)
            del self._pending[decision.id]
            self._settled[decision.id] = payload
            ps = self._pair(decision.contract, decision.state, decision.action)
            ps.buffered[seq] = (dict(potential_events), dict(realized_events))
            while ps.n + 1 in ps.buffered:
                labels, realized = ps.buffered.pop(ps.n + 1)
                ps.n += 1
                for e in self.tau:
                    val = labels.get(e)
                    ps.x[e] += int(val != 0)
                    ps.lower_x[e] += int(val == 1 or realized[e] == 1)
                if ps.status == 'qualifying' and ps.n in self.checks:
                    a = self.alpha / self.L
                    if all(cp_upper(ps.x[e], ps.n, a) <= self.tau[e] for e in self.tau):
                        ps.status = 'admitted'
                    elif self.reject and any(cp_lower(ps.lower_x[e], ps.n, a) > self.tau[e] for e in self.tau):
                        ps.status = 'rejected'
            return True

    def status(self, bundle, state, action, *, contract=None) -> str:
        with self._lock:
            k = (bundle if contract is None else contract, state, action)
            return self.pairs[k].status if k in self.pairs else 'qualifying'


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
