"""Tests for harness v5 cap-overflow routing. Run: python -m unittest v5/test_v5.py (from repo root)
or (cd v5 && python -m unittest test_v5 -v)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness_v5 import AdmissionController, ActionRegistry, ActionSpec, BudgetService, Kind  # noqa: E402


def controller(budget=50, overflow='supervise', max_auto=1):
    reg = ActionRegistry([ActionSpec('w', Kind.WRITE), ActionSpec('r', Kind.READ)])
    keys = {('c', 0, 'w')}
    return AdmissionController(reg, BudgetService({'e': budget}), {'e': 0.5}, global_alpha=0.05,
                               eligible_keys=keys, max_auto=max_auto, overflow=overflow, n0=30, L=1)


def qualify(ctl, n=30):
    for _ in range(n):
        d = ctl.decide('p', 0, 'w', contract='c'); assert d.verdict == 'supervise'
        ctl.record_label(d, {'e': 0}, {'e': 0})
    assert ctl.status('p', 0, 'w', contract='c') == 'admitted'


class OverflowRouting(unittest.TestCase):
    def test_within_cap_is_allow(self):
        ctl = controller(); qualify(ctl)
        self.assertEqual(ctl.decide('p', 0, 'w', contract='c').verdict, 'allow')

    def test_beyond_cap_demotes_to_supervision(self):
        ctl = controller(); qualify(ctl); ctl.decide('p', 0, 'w', contract='c')
        d = ctl.decide('p', 0, 'w', contract='c')
        self.assertEqual(d.verdict, 'supervise'); self.assertIn('demoted', d.reason)
        self.assertEqual(ctl.budget.reserved['e'], 1)
        ctl.record_label(d, {'e': 0}, {'e': 0})
        self.assertEqual(ctl.budget.reserved['e'], 0); self.assertEqual(ctl.n_auto, 1)

    def test_beyond_cap_with_exhausted_budget_falls_back(self):
        ctl = controller(budget=1); qualify(ctl); ctl.decide('p', 0, 'w', contract='c')
        d = ctl.decide('p', 0, 'w', contract='c'); ctl.record_label(d, {'e': 1}, {'e': 1})
        self.assertTrue(ctl.budget.exhausted())
        d2 = ctl.decide('p', 0, 'w', contract='c')
        self.assertEqual(d2.verdict, 'fallback'); self.assertIn('exposure', d2.reason)

    def test_legacy_routing_falls_back(self):
        ctl = controller(overflow='fallback'); qualify(ctl); ctl.decide('p', 0, 'w', contract='c')
        d = ctl.decide('p', 0, 'w', contract='c')
        self.assertEqual(d.verdict, 'fallback'); self.assertEqual(ctl.budget.reserved['e'], 0)

    def test_demotion_never_exceeds_autonomous_cap(self):
        ctl = controller(max_auto=3); qualify(ctl)
        verdicts = []
        for _ in range(10):
            d = ctl.decide('p', 0, 'w', contract='c'); verdicts.append(d.verdict)
            if d.verdict == 'supervise': ctl.record_label(d, {'e': 0}, {'e': 0})
        self.assertEqual(verdicts.count('allow'), 3); self.assertEqual(ctl.n_auto, 3)

    def test_invalid_overflow_rejected(self):
        with self.assertRaises(ValueError):
            controller(overflow='allow')


if __name__ == '__main__':
    unittest.main()
