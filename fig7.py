import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(6.4, 6.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
def box(x, y, w, h, title, sub, fc='#f3f3f3', ec='#333333'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=11, weight='bold')
    ax.text(x + w / 2, y + h * 0.30, sub, ha='center', va='center', fontsize=8.6)
def arrow(x, y0, y1):
    ax.annotate('', (x, y1), (x, y0), arrowprops=dict(arrowstyle='-|>', color='#444', lw=1.3))
box(2, 84, 30, 12, 'Training', '12 SUs · 6,912 GPUs')
box(35, 84, 30, 12, 'Inference', '4 SUs · 2,304 GPUs')
box(68, 84, 30, 12, 'RL / reserve', '2 SUs · 1,152 GPUs')
for x in (17, 50, 83): arrow(x, 83.5, 78.5)
box(2, 65, 96, 12, 'Platform', 'Slurm · Kubernetes · NCCL · checkpoint storage')
arrow(50, 64.5, 59.5)
box(2, 46, 96, 12, 'RL-Ops harness', 'candidate → promotion → action admission', fc='#e8f0fb', ec='#2e6fba')
arrow(50, 45.5, 40.5)
box(2, 27, 96, 12, 'Privileged executor', 'versioned authority · supervised-event budget · human review', fc='#e8f0fb', ec='#2e6fba')
arrow(50, 26.5, 21.5)
box(2, 8, 96, 12, 'AI fabric: 18 SUs · 144 NVL72 racks', 'NVLink 5 · NDR400 InfiniBand · Ethernet storage')
ax.text(50, 2, '30-MW facility envelope · independent power and cooling interlocks (outside the learner)', ha='center', fontsize=8.6)
fig.tight_layout(); fig.savefig('out/fig7_factory.png', dpi=250)
