import json
from revision_grid import jobs,worker
from sim import run as legacy_run
from configs import CFGS
from pathlib import Path
old=[json.loads(l) for l in Path('results/dev.jsonl').open()]; new=[json.loads(l) for l in Path('results/revision.jsonl').open()]
for e,c,r,s in [('incident','C2','M',0),('storage','C2+ladder','A',0),('cluster','C1+ladder','M',0)]:
 x=next(x for x in old if (x['env'],x['cfg'],x['regime'],x['seed'])==(e,c,r,s)); y=json.loads(json.dumps(legacy_run(e,CFGS[c],r,s))); assert all(x[k]==y[k] for k in y if k!='log'); print('legacy exact',e,c,r,s)
for e,c,r,s in [('incident','online_global','M',24),('storage','frozen_tree','A',25),('cluster','online_global','A',26)]:
 j=next(j for j in jobs() if (j[0],j[1].name,j[2],j[3])==(e,c,r,s)); y=json.loads(json.dumps(worker(j))); x=next(x for x in new if (x['env'],x['cfg'],x['regime'],x['seed'])==(e,c,r,s)); assert x==y; print('revision exact',e,c,r,s)
