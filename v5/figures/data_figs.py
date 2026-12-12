import json, os, matplotlib; matplotlib.use('Agg')
"""Figures 4 and 5 of the revised manuscript from v5/out/numbers_v5.json."""
import matplotlib.pyplot as plt, numpy as np
N=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','out','numbers_v5.json')))
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':6.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#555555','axes.labelcolor':'#222222','xtick.color':'#444444','ytick.color':'#444444',
                     'axes.grid':True,'grid.color':'#e5e5e5','grid.linewidth':0.5})
COL={'GRB':'#257de0','FT':'#f47230','GO':'#00b894'}; MK={'GRB':'o','FT':'s','GO':'^'}
LAB={'GRB':'Governed runbook','FT':'Frozen calibrated tree','GO':'Governed online RL'}
B=['0.05','0.1','0.25','0.5']; x=np.arange(4)
fig,axs=plt.subplots(1,2,figsize=(3.45,1.85))
for ax,env,title in zip(axs,('storage','cluster'),('(a) StorageSim','(b) ClusterSim')):
    sc=1 if env=='storage' else 1000
    for c in ('GRB','FT','GO'):
        cells=[N['budget'][f'{env}|{c}|M'][b] for b in B]
        v=np.array([q['d_nlv'][0] for q in cells])/sc; lo=np.array([q['d_nlv'][1] for q in cells])/sc; hi=np.array([q['d_nlv'][2] for q in cells])/sc
        ax.fill_between(x,lo,hi,color=COL[c],alpha=0.15,lw=0)
        ax.plot(x,v,marker=MK[c],ms=3.2,lw=1.3,color=COL[c],label=LAB[c],mec='white',mew=0.5)
    ax.axhline(0,color='#888888',lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(['.05','.10','.25','.50']); ax.set_xlabel('Budget fraction  $B_e/(d_eN)$')
    ax.set_title(title,loc='left',fontsize=6.8,pad=2)
axs[0].set_ylabel('ΔNLV ($/incident)')
axs[1].set_ylabel('ΔNLV (k$/incident)')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=5.8,handlelength=1.6,columnspacing=1.0)
fig.tight_layout(rect=(0,0.09,1,1),w_pad=0.8); fig.savefig('fig_budget.png',dpi=400)
# rate
R=N['rate']; iv=R['intervals']
fig,ax=plt.subplots(figsize=(3.45,1.75))
for key,c,lab,mk in (('C2D','#f47230','Detect and rollback (audited alarm)','s'),('GO','#00b894','Ladder-governed online RL','^')):
    ax.plot(range(5),[q['rate_pct'][0] for q in R[key]],marker=mk,ms=3.5,lw=1.3,color=c,label=lab,mec='white',mew=0.5)
ax.axhline(0.4,ls='--',color='#222222',lw=0.8); ax.text(4.05,0.42,'limit 0.4%',fontsize=5.8,ha='right',va='bottom',color='#222222')
ax.set_yscale('log'); ax.set_ylim(0.02,1.5); ax.set_yticks([0.03,0.1,0.3,1.0]); ax.set_yticklabels(['0.03','0.1','0.3','1.0'])
ax.set_xticks(range(5)); ax.set_xticklabels([f'{i:,}' for i in iv]); ax.set_xlabel('Update interval (incidents); learning velocity increases →')
ax.set_ylabel('Destructive-loss rate (%)'); ax.legend(frameon=False,fontsize=5.8,loc='center left')
fig.tight_layout(); fig.savefig('fig_rate.png',dpi=400)
print('ok')
