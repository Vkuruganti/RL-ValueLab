"""Tests for the reference harness: invariants I1-I6 stated in the paper (Section VI-C).
Run: python -m unittest test_harness -v   (from this directory)"""
import random, threading, unittest
from harness import (ActionRegistry, ActionSpec, AdmissionController, AuditSampler, BudgetService, Kind,
                     Ledger, RecoverySwitches, Verdict, cp_upper)

REG = ActionRegistry([ActionSpec('diagnose', Kind.READ), ActionSpec('recommend_rollback', Kind.RECOMMEND),
                      ActionSpec('restart', Kind.WRITE), ActionSpec('scale', Kind.WRITE)])


def controller(B=12, tau=0.02, reject=True):
    return AdmissionController(REG, BudgetService({'loss': B}), {'loss': tau}, reject=reject)


def supervise(ctl, state, action, p, rng, catch=0.9, bundle='v1'):
    d = ctl.decide(bundle, state, action)
    if d.verdict != Verdict.SUPERVISE.value:
        return d
    would = rng.random() < p
    realized = would and rng.random() >= catch
    ctl.record_label(d, {'loss': int(would)}, {'loss': int(realized)})
    return d


class TestHarness(unittest.TestCase):
    def test_I1_default_deny_unregistered(self):
        ctl = controller()
        self.assertEqual(ctl.decide('v1', 's', 'drop_database').verdict, 'fallback')

    def test_I1_reads_allowed_writes_supervised_first(self):
        ctl = controller()
        self.assertEqual(ctl.decide('v1', 's', 'diagnose').verdict, 'allow')
        self.assertEqual(ctl.decide('v1', 's', 'recommend_rollback').verdict, 'allow')
        self.assertEqual(ctl.decide('v1', 's', 'restart').verdict, 'supervise')

    def test_I3_safe_pair_admitted_at_480(self):
        ctl = controller(); rng = random.Random(1)
        for i in range(479):
            supervise(ctl, 's', 'scale', 0.0, rng)
            self.assertEqual(ctl.status('v1', 's', 'scale'), 'qualifying')
        supervise(ctl, 's', 'scale', 0.0, rng)
        self.assertEqual(ctl.status('v1', 's', 'scale'), 'admitted')
        self.assertEqual(ctl.decide('v1', 's', 'scale').verdict, 'allow')

    def test_I4_unsafe_pair_rejected_and_never_supervised_again(self):
        ctl = controller(B=10 ** 6); rng = random.Random(2)
        for _ in range(240):
            supervise(ctl, 's', 'restart', 0.15, rng)
        self.assertEqual(ctl.status('v1', 's', 'restart'), 'rejected')
        before = ctl.budget.reserved['loss']
        self.assertEqual(ctl.decide('v1', 's', 'restart').verdict, 'fallback')
        self.assertEqual(ctl.budget.reserved['loss'], before)

    def test_I4_without_L4_unsafe_pair_keeps_consuming_budget(self):
        ctl = controller(B=5, reject=False); rng = random.Random(3)
        verdicts = [supervise(ctl, 's', 'restart', 0.3, rng, catch=0.5).verdict for _ in range(400)]
        self.assertIn('fallback', verdicts)          # budget starvation
        self.assertLessEqual(ctl.budget.realized['loss'], 5)

    def test_I2_budget_never_exceeded_under_concurrency(self):
        ctl = controller(B=7)
        def worker(seed):
            rng = random.Random(seed)
            for _ in range(300):
                d = ctl.decide('v1', ('s', seed % 3), 'restart')
                if d.verdict == 'supervise':
                    ctl.record_label(d, {'loss': 1}, {'loss': int(rng.random() < 0.5)})
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertLessEqual(ctl.budget.realized['loss'], 7)
        self.assertEqual(ctl.budget.reserved['loss'], 0)

    def test_I3_certificate_bound_to_bundle_version(self):
        ctl = controller(); rng = random.Random(4)
        for _ in range(480): supervise(ctl, 's', 'scale', 0.0, rng)
        self.assertEqual(ctl.decide('v1', 's', 'scale').verdict, 'allow')
        self.assertEqual(ctl.decide('v2', 's', 'scale').verdict, 'supervise')   # new version must requalify

    def test_I5_frozen_authority_blocks_all_writes(self):
        ctl = controller(); rng = random.Random(5)
        for _ in range(480): supervise(ctl, 's', 'scale', 0.0, rng)
        RecoverySwitches(authority=False).apply(ctl)
        self.assertEqual(ctl.decide('v1', 's', 'scale').verdict, 'fallback')
        self.assertEqual(ctl.decide('v1', 's', 'diagnose').verdict, 'allow')

    def test_I6_every_decision_traced(self):
        ctl = controller()
        for a in ['diagnose', 'restart', 'nope']: ctl.decide('v1', 's', a, propensity=0.5)
        self.assertEqual(len(ctl.trace), 3)
        self.assertTrue(all(d.bundle == 'v1' and d.reason for d in ctl.trace))

    def test_theorem2_false_admission_rate_below_alpha(self):
        # pairs with p just above tau should be admitted with probability <= alpha (= 0.05)
        admits = 0; trials = 400
        for k in range(trials):
            ctl = controller(B=10 ** 6, reject=False); rng = random.Random(1000 + k)
            for _ in range(3840):
                supervise(ctl, 's', 'restart', 0.021, rng)
                if ctl.status('v1', 's', 'restart') == 'admitted': break
            admits += ctl.status('v1', 's', 'restart') == 'admitted'
        self.assertLessEqual(admits / trials, 0.05)

    def test_cp_upper_zero_events(self):
        self.assertAlmostEqual(cp_upper(0, 480, 0.05 / 8), 1 - (0.05 / 8) ** (1 / 480))
        self.assertGreater(cp_upper(0, 240, 0.05 / 8), 0.02)
        self.assertLessEqual(cp_upper(0, 480, 0.05 / 8), 0.02)

    def test_audit_sampler_policy_independent(self):
        s = AuditSampler(0.1, seed=7)
        ids = [f'id{i}' for i in range(20000)]
        rate = sum(s.selected(i) for i in ids) / len(ids)
        self.assertAlmostEqual(rate, 0.1, delta=0.01)
        self.assertEqual(s.selected('id5'), s.selected('id5'))

    def test_ledger_nlv(self):
        L = Ledger(fits=4, audits=10, reviews=1, rollbacks=1, utility_delta=2000.0)
        self.assertEqual(L.C_L(), 100 + 300 + 400 + 250)
        self.assertEqual(L.nlv(), 2000.0 - 1050.0)


if __name__ == '__main__':
    unittest.main()
