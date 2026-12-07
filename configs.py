"""Configuration definitions (Table V)."""
from sim import Cfg
C4_BASE = dict(learn='batch', interval=2500, ladder=True, value='lcb', business=True, integrity=True,
               constraint='ladder', canary='audit', explore='tiered', audit=0.10)
CFGS = {
    'C1': Cfg('C1'),
    'C2': Cfg('C2', learn='online', interval=100),
    'C3': Cfg('C3', learn='batch', interval=2500, value='point', canary='proxy'),
    'C3+audit': Cfg('C3+audit', learn='batch', interval=2500, value='point', canary='proxy', constraint='plain', audit=0.10),
    'C3+detect': Cfg('C3+detect', learn='batch', interval=2500, value='point', canary='proxy', detect=True, audit=0.10),
    'C4': Cfg('C4', **C4_BASE),
    'C4-noaudit': Cfg('C4-noaudit', **{**C4_BASE, 'business': False, 'integrity': False, 'canary': 'proxy', 'audit': 0.0}),
    'A1': Cfg('A1', **{**C4_BASE, 'ladder': False, 'constraint': 'plain'}),
    'A2': Cfg('A2', **{**C4_BASE, 'integrity': False}),
    'A3': Cfg('A3', **{**C4_BASE, 'value': 'point'}),
    'C4-U': Cfg('C4-U', **{**C4_BASE, 'explore': 'uniform'}),
    'A5': Cfg('A5', **{**C4_BASE, 'business': False}),
    'C2+ladder': Cfg('C2+ladder', learn='online', interval=100, ladder=True),
    'C2+detect': Cfg('C2+detect', learn='online', interval=100, detect=True, audit=0.10),
    'C1+ladder': Cfg('C1+ladder', ladder=True),
}
# L4 variants (rejection boundary), introduced after diagnosing budget starvation on IncidentSim seeds 0-11
for _k in ['C4', 'C4-U', 'C2+ladder', 'C1+ladder']:
    CFGS[_k + '+L4'] = __import__('dataclasses').replace(CFGS[_k], name=_k + '+L4', reject=True)
