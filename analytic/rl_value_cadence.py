"""Reproducible stylized lifecycle/cadence analysis for production RL.
Not a trained RL controller or production measurement. Run with Python 3, numpy,
scipy, matplotlib. Outputs CSV and figure next to this script.
"""
from pathlib import Path
import csv, math
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
RATE=100.; B=8.; C=1.5; FIXED_RATE=100.; NU=.04; DELAY=.5; K=120.

def hourly(h,nu=NU,b=B,k=K,d=DELAY):
    x=nu*h
    freshness=math.exp(-nu*d)*(-math.expm1(-x)/x if x else 1.)
    return RATE*(b*freshness-C)-FIXED_RATE-k/h

def optimum(nu=NU,b=B,k=K,d=DELAY):
    A=RATE*b*math.exp(-nu*d); B0=k*nu
    if B0>=A or A<=0: return math.inf,-RATE*C-FIXED_RATE
    x=brentq(lambda x:-math.expm1(-x)-x*math.exp(-x)-B0/A,1e-12,100)
    return x/nu,hourly(x/nu,nu,b,k,d)

def simulate(h,seed,nu=NU,b=B,k=K,d=DELAY,n=100000):
    # Independent random decision ages within cycles; Bernoulli no-change event
    # Conditional on age, probability no change exp(-nu*age). This is a numerical
    # integration check, not a time-series simulator with independent incidents.
    rng=np.random.default_rng(seed)
    ages=d+rng.uniform(0,h,n)
    fresh=rng.random(n)<np.exp(-nu*ages)
    return RATE*(b*fresh.mean()-C)-FIXED_RATE-k/h

def main():
    hstar,vstar=optimum()
    rows=[]
    for h in [.25,1.,hstar,4.,8.,24.,168.]:
        vals=np.array([simulate(h,s) for s in range(12)])
        half=2.201*vals.std(ddof=1)/np.sqrt(len(vals))
        rows.append([h,hourly(h),vals.mean(),vals.mean()-half,vals.mean()+half])
    with (P/'rl_value_cadence_results.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['interval_hours','analytic_net_usd_per_hour','mc_mean','mc_ci95_low','mc_ci95_high']);w.writerows(rows)
    with (P/'rl_value_sensitivity.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['change_rate_per_hour','gross_fresh_benefit_per_decision','update_cost_usd','optimal_interval_hours','best_periodic_net_usd_per_hour','adopt_over_baseline']);
        for nu in [.005,.02,.04,.1,.25]:
            for b in [1.,2.5,4.,8.,12.]:
                for k in [30.,120.,480.]:
                    h,v=optimum(nu,b,k);w.writerow([nu,b,k,h,v,v>0])
    print('optimum',hstar,vstar,'rows',rows)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    hs=np.geomspace(.15,168,500)
    fig,ax=plt.subplots(figsize=(5.7,3.4))
    for b,style in [(8,'-'),(4,'--'),(2.5,':')]:
        ax.plot(hs,[hourly(h,b=b) for h in hs],style,label=f'Fresh benefit ${b:g}/decision',linewidth=1.8)
    ax.axhline(0,color='black',linewidth=.8,label='Incumbent (zero incremental value)')
    ax.scatter([hstar],[vstar],color='black',s=20,zorder=5)
    ax.annotate(f'{hstar:.2f} h; ${vstar:.0f}/h',(hstar,vstar),xytext=(10,-22),textcoords='offset points',fontsize=8)
    ax.set(xscale='log',xlabel='Policy refresh interval (hours)',ylabel='Incremental net value ($/hour)',ylim=(-550,550));ax.legend(fontsize=7,loc='lower right');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/'rl_value_cadence.png',dpi=250);plt.close(fig)
if __name__=='__main__':main()
