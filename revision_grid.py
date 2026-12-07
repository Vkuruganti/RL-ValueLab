"""Exploratory audit extension. Original simulator and data remain unchanged."""
import json, dataclasses, os, math
from multiprocessing import Pool
from sim_revision import run,Cfg,compiled
from pathlib import Path
import numpy as np
R=dataclasses.replace
BASE=Cfg('base',ladder=True, reject=True,eps=.02)
variants=[Cfg('runbook',ladder=True,reject=True),Cfg('read_tree',ladder=True,baseline='read_tree'),Cfg('frozen_tree',ladder=True,reject=True,baseline='frozen_tree'),R(BASE,name='online_local',learn='online',strict=False),R(BASE,name='online_global',learn='online'),R(BASE,name='periodic_global',learn='online',interval=2500)]
def jobs():
 return [(env,c,reg,seed) for env in ['incident','storage','cluster'] for reg in 'MA' for c in variants for seed in range(24,30)]
def worker(j):
 env,c,reg,seed=j
 out=run(env,c,reg,seed,trace_every=0)
 return out
if __name__=='__main__':
 with Pool(5) as pool,open('results/revision.jsonl','w') as f:
  for r in pool.imap_unordered(worker,jobs()):
   f.write(json.dumps(r)+'\n'); f.flush()
 print('complete',len(jobs()))
