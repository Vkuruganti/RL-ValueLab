import unittest
from dataclasses import replace
from harness import *
class Regression(unittest.TestCase):
 def ctl(self, B=5, **kw):
  return AdmissionController(ActionRegistry([ActionSpec('w', Kind.WRITE)]),BudgetService({'e':B}),{'e':.02},**kw)
 def test_duplicate(self):
  c=self.ctl(1); d=c.decide('p','s','w'); self.assertTrue(c.record_label(d,{'e':1},{'e':1})); self.assertFalse(c.record_label(d,{'e':1},{'e':1})); self.assertEqual(c.budget.realized['e'],1); self.assertEqual(c.budget.reserved['e'],0)
 def test_conflict_and_forgery(self):
  c=self.ctl(); d=c.decide('p','s','w');
  with self.assertRaises(ValueError): c.record_label(replace(d,state='other'),{'e':0},{'e':0})
  c.record_label(d,{'e':0},{'e':0})
  with self.assertRaises(ValueError): c.record_label(d,{'e':1},{'e':0})
 def test_replay(self):
  c=self.ctl(); d=c.decide('p','s','w');
  for _ in range(480): c.record_label(d,{'e':0},{'e':0})
  self.assertEqual(c.pairs[('p','s','w')].n,1)
 def test_unknown(self):
  c=self.ctl(); d=c.decide('p','s','w');
  with self.assertRaises(ValueError): c.record_label(d,{}, {})
  self.assertEqual(c.budget.reserved['e'],1); c.record_label(d,{}, {'e':0})
  for _ in range(479): c.record_label(c.decide('p','s','w'),{}, {'e':0})
  self.assertEqual(c.status('p','s','w'),'qualifying'); self.assertEqual(c.pairs[('p','s','w')].x['e'],480)
 def test_order(self):
  c=self.ctl(); a=c.decide('p','s','w'); b=c.decide('p','s','w'); c.record_label(b,{'e':0},{'e':0}); self.assertEqual(c.pairs[('p','s','w')].n,0); c.record_label(a,{'e':0},{'e':0}); self.assertEqual(c.pairs[('p','s','w')].n,2)
 def test_contract(self):
  c=self.ctl();
  for _ in range(480): c.record_label(c.decide('p1','s','w',contract='c'),{'e':0},{'e':0})
  self.assertEqual(c.decide('p2','s','w',contract='c').verdict,'allow'); self.assertEqual(c.decide('p2','s','w',contract='new').verdict,'supervise')
 def test_global_exposure(self):
  c=self.ctl(global_alpha=.05,eligible_keys={('c','s','w')},max_auto=1)
  for _ in range(480): c.record_label(c.decide('p','s','w',contract='c'),{'e':0},{'e':0})
  self.assertEqual(c.decide('p2','s','w',contract='c').verdict,'allow'); self.assertEqual(c.decide('p2','s','w',contract='c').verdict,'fallback'); self.assertEqual(c.decide('p','s','w',contract='new').verdict,'fallback')
if __name__=='__main__': unittest.main()
