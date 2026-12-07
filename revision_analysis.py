"""Reproduce audit extension tables and illustrative 3-year investment ledger."""
import csv,json,math,collections
from pathlib import Path
import numpy as np
from sim_revision import compiled
P=Path(__file__).parent
orig=[json.loads(l) for f in ('dev','fresh') for l in (P/f'results/{f}.jsonl').open()]
new=[json.loads(l) for l in (P/'results/revision.jsonl').open()]
assert len(new)==216
rng=np.random.default_rng(8675309)
def ci(x):
 x=np.asarray(x); b=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(1)
 return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
def nlv(r):return r['meanU']-r['C_L']/r['N']
def breach(r):return bool(np.any(np.array(r['ev_rate'])>compiled(r['env']).d))
lad=[r for r in orig if r['cfg_detail']['ladder']]; cells=collections.defaultdict(list)
for r in lad:cells[r['group'],r['env'],r['regime'],r['cfg']].append(r)
assert all(len(v)==12 for v in cells.values())
census=dict(original_runs=len(orig),ladder_runs=len(lad),ladder_cells=len(cells),ladder_cells_within=sum(np.all(np.mean([r['ev_rate'] for r in v],0)<=compiled(v[0]['env']).d) for v in cells.values()),individual_breaches=sum(map(breach,lad)),breaches_by_env=dict(collections.Counter(r['env'] for r in lad if breach(r))),admissions=sum(r['admitted_pairs'] for r in lad),max_mean_limit_ratio=max(max(np.mean([r['ev_rate'] for r in v],0)/compiled(v[0]['env']).d) for v in cells.values()))
assert all(r['admitted_max_p_over_tau']<=1 for r in lad)
# Direct original ClusterSim contrast, matched by seed.
cluster={}
for reg in 'MA':
 a={r['seed']:r for r in orig if r['group']=='cluster' and r['regime']==reg and r['cfg']=='C4-U eps.02'}
 b={r['seed']:r for r in orig if r['group']=='cluster' and r['regime']==reg and r['cfg']=='C1+ladder'}
 cluster[reg]=ci([nlv(a[s])-nlv(b[s]) for s in sorted(a)])
G=collections.defaultdict(list)
for r in new:G[r['env'],r['regime'],r['cfg']].append(r)
rows=[]
for env in ['incident','storage','cluster']:
 m=compiled(env)
 for reg in 'MA':
  base={r['seed']:r for r in G[env,reg,'runbook']}; rb={r['seed']:r for r in G[env,reg,'read_tree']}; ft={r['seed']:r for r in G[env,reg,'frozen_tree']}
  for cfg in ['runbook','read_tree','frozen_tree','online_local','online_global','periodic_global']:
   v=sorted(G[env,reg,cfg],key=lambda x:x['seed']); assert len(v)==6
   delta=ci([nlv(r)-nlv(base[r['seed']]) for r in v]); delta_read=ci([nlv(r)-nlv(rb[r['seed']]) for r in v]); delta_frozen=ci([nlv(r)-nlv(ft[r['seed']]) for r in v]); rate=np.mean([r['ev_rate'] for r in v],0)
   cap=v[0]['auto_cap']; alpha=v[0]['alpha_pair']; assert all(r['admitted_max_p_over_tau']<=1 for r in v)
   if cap is not None:
    assert max(r['auto_writes'] for r in v)<=cap
    assert all(np.floor(.1*m.d*r['N']) .astype(int).tolist()==[math.floor(.1*float(d)*r['N']) for d in m.d] for r in v)
    assert all(np.all(np.array(r['sup_events'])<=np.floor(.1*m.d*r['N'])) for r in v)
    assert np.all(np.floor(.1*m.d*32000)/32000+5*m.d*cap/32000+.0002<=m.d+1e-12)
   rows.append(dict(env=env,regime=reg,cfg=cfg,n=len(v),nlv_abs=float(np.mean([nlv(r) for r in v])),delta_runbook=delta[0],low=delta[1],high=delta[2],delta_read=delta_read,delta_frozen=delta_frozen,rate=[float(x) for x in rate],breaches=sum(map(breach,v)),mean_admitted=float(np.mean([r['admitted_pairs'] for r in v])),mean_auto=float(np.mean([r['auto_writes'] for r in v])),cap=cap,alpha_pair=alpha,mean_supervised=float(np.mean([r['supervised'] for r in v])),mean_exposure_routes=float(np.mean([r['exposure_routes'] for r in v]))))
# Three-year scenario vs safe governed verified recovery, not unverified restart.
r=.08; F=1_200_000; fixed=180_000; per=300; minute=153.60; fraction=.6
annuity=sum((1+r)**-t for t in (1,2,3)); cases=[]
for name,volume,mins in [('Downside',600,6),('Base',1200,12),('Upside',1800,18)]:
 gross=volume*fraction*mins*minute; var=volume*per; cash=gross-var-fixed; npv=-F+cash*annuity; exp=F+(var+fixed)*annuity; break_even=(F/annuity+fixed)/(fraction*mins*minute-per) if fraction*mins*minute>per else None
 payback=next((t for t in (1,2,3) if cash*sum((1+r)**-i for i in range(1,t+1))>=F),None)
 cases.append(dict(case=name,volume=volume,minutes=mins,gross=gross,variable=var,annual_net=cash,npv=npv,roli=npv/exp,break_even_annual=math.ceil(break_even) if break_even else None,discounted_payback_year=payback))
output=dict(census=census,original_cluster_contrast=cluster,new_runs=len(new),new_incidents=sum(r['N'] for r in new),rows=rows,investment_assumptions=dict(initial=F,fixed_per_year=fixed,variable_per_incident=per,minute_value=minute,fraction=fraction,discount_rate=r,years=3),investment=cases)
(P/'out/revision_numbers.json').write_text(json.dumps(output,indent=2,default=lambda x:x.item()))
with (P/'out/revision_results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
with (P/'out/investment_cases.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=cases[0].keys());w.writeheader();w.writerows(cases)
print(census,cluster,cases)
for r in rows: print(r['env'],r['regime'],r['cfg'],round(r['delta_runbook'],1),round(r['low'],1),round(r['high'],1),[round(x*100,4) for x in r['rate']],r['breaches'],round(r['mean_admitted'],1),round(r['mean_auto']),r['cap'])
