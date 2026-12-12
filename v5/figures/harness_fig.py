import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Serif'})
BLUE='#257de0'; ORANGE='#f47230'; AQUA='#00b894'; INK='#222222'; GREY='#555555'
fig,ax=plt.subplots(figsize=(3.45,3.35)); ax.set_xlim(-4,106); ax.set_ylim(0,100); ax.axis('off')
def box(x0,y0,x1,y1,title,sub,edge=INK,fill='#f5f5f5'):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle='round,pad=0.4,rounding_size=1.5',fc=fill,ec=edge,lw=0.9))
    h=y1-y0
    ax.text((x0+x1)/2,y1-h*0.27,title,ha='center',va='center',fontsize=6.6,weight='bold',color=INK)
    ax.text((x0+x1)/2,y0+h*0.36,sub,ha='center',va='center',fontsize=5.4,color='#333333',linespacing=1.12)
def arr(x1,y1,x2,y2,col=INK,rad=0.0,lab=None,lx=0,ly=0):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8,color=col,shrinkA=0,shrinkB=0,connectionstyle=f'arc3,rad={rad}',mutation_scale=7))
    if lab: ax.text(lx,ly,lab,fontsize=5.3,color=GREY,style='italic',ha='center',va='center')
box(2,83,47,97,'Any policy','tabular · neural ·\nLLM agent · runbook')
box(53,83,98,97,'Recovery switches','freeze learning,\nexploration, authority')
box(2,57,98,76,'Admission controller','action registry (default deny) · ladder L1–L4\nfinite risk registry · certificates keyed by action contract\nautonomous cap M; overflow demoted to supervision',edge=BLUE,fill='#eaf2fc')
box(1,31,32,48,'Executor','ALLOW\nadmitted,\nwithin cap M',edge=AQUA,fill='#e6f7f2')
box(34.5,31,65.5,48,'Reviewer','SUPERVISE\nqualifying, or\nbeyond cap M',edge=ORANGE,fill='#fdeee6')
box(68,31,99,48,'Escalation','FALLBACK\nrejected, budget\nexhausted, frozen',)
box(2,3,47,19,'Budget service','reserve per supervised\nproposal; verified settlement',edge=BLUE,fill='#eaf2fc')
box(53,3,98,19,'Label capture','potential-event label\n→ L3 admit, L4 reject')
arr(24.5,82.6,24.5,76.6,lab='proposal',lx=33,ly=79.6)
arr(75.5,82.6,75.5,76.6,col=GREY)
arr(20,56.6,16.5,48.4); arr(50,56.6,50,48.4); arr(80,56.6,83.5,48.4)
arr(57,30.6,70,19.4,col=ORANGE)
arr(1.2,61,1.2,15,col=BLUE,rad=0.35,lab='reserve',lx=-1.5,ly=38)
arr(99.2,15,99.6,60,col=GREY,rad=0.35,lab='labels',lx=106.5,ly=46)
fig.savefig('fig_harness.png',dpi=400,bbox_inches='tight',pad_inches=0.02)
