"""FactorySim-10K queue sensitivity: illustrative M/M/c approval queue, not a trained RL system.
Python 3 + NumPy; writes factorysim_queue_results.csv beside this file.
"""
import csv, heapq, math
from pathlib import Path
import numpy as np
RATE=10.0; N=35000; WARM=5000; SEEDS=range(12)
GPU=4608; COST=2.; LOSS=GPU*COST*48; MINUTE=GPU*COST/60
FAST=20*MINUTE+.03*LOSS; VERIFIED=90*MINUTE+.001*LOSS

def erlang_c(lam,c,mu=RATE):
    a=lam/mu; rho=a/c
    if rho>=1: return math.inf
    tail=a**c/math.factorial(c)/(1-rho)
    p=tail/(sum(a**i/math.factorial(i) for i in range(c))+tail)
    return 60*(p/(c*mu-lam)+1/mu)

def trial(lam,c,seed):
    rng=np.random.default_rng(seed)
    arrivals=np.cumsum(rng.exponential(1/lam,N)); services=rng.exponential(1/RATE,N)
    free=[0.]*c; heapq.heapify(free); vals=[]
    for i,(a,s) in enumerate(zip(arrivals,services)):
        finish=max(a,heapq.heappop(free))+s; heapq.heappush(free,finish)
        if i>=WARM: vals.append((finish-a)*60)
    return float(np.mean(vals))

def main():
    rows=[]
    for lam in (4.,8.,9.5,12.):
        for c in (1,2,3):
            theory=erlang_c(lam,c)
            if not math.isfinite(theory):
                rows.append([lam,c,lam/(c*RATE),'unstable','','','','']); continue
            a=np.array([trial(lam,c,s) for s in SEEDS]); mean=a.mean(); half=2.201*a.std(ddof=1)/math.sqrt(len(a))
            rows.append([lam,c,lam/(c*RATE),theory,mean,mean-half,mean+half,FAST-VERIFIED-MINUTE*theory])
    p=Path(__file__).with_name('factorysim_queue_results.csv')
    with p.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['arrival_per_hour','reviewers','utilization','analytic_system_minutes','sim_mean_minutes','sim_ci95_low','sim_ci95_high','expected_savings_usd_per_incident_excl_review_labor']); w.writerows(rows)
    for r in rows: print(r)
if __name__=='__main__': main()
