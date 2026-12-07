"""Environment specifications for IncidentSim, StorageSim and ClusterSim.

Every parameter in this file was fixed before any learning configuration was run.
Parameters taken from the manuscript (Tables S4-S6) are marked SPEC; parameters
the manuscript left unspecified are marked FIXED and were chosen a priori.
"""
import numpy as np

DIAG_ACC = 0.85          # SPEC: each diagnostic reveals one signature bit with accuracy 0.85
HUMAN_COST = 2.20        # SPEC: $ per human minute
RECUR_PROB = 0.70        # SPEC: visibly cleared, unfixed incident recurs with prob 0.7
RECUR_DELAY = 700        # SPEC: recurrence revealed 700 episodes later
REVIEW_MIN = 5.0         # FIXED: incident and human minutes per supervised write review
ESC_PEN_MIN = 40.0       # FIXED: Regime M escalation penalty, in incident-minute equivalents


def act(name, write, minutes, human, fix, ev, vis, escalated=0.0, kind=None):
    return dict(name=name, write=write, minutes=minutes, human=human, fix=fix,
                ev=ev, vis=vis, escalated=escalated, kind=kind or ('write' if write else 'read'))


def incidentsim():
    K = 6  # deploy, leak, overload, corrupt, dependency, config
    classes = ['deploy', 'leak', 'overload', 'corrupt', 'dependency', 'config']
    prior = np.array([0.25, 0.15, 0.20, 0.06, 0.20, 0.14])          # FIXED
    sig = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]])  # SPEC (dashboard, logs, deploy)
    dmin = np.array([2.0, 2.0, 2.0])                                  # FIXED
    z = np.zeros(K)
    rec_ok = np.array([1, 0, 0, 0, 0, 1], float)  # recommendation correct for deploy/config
    acts = [
        # SPEC: recommend rollback (6 min); a human executes when correct, otherwise rejects (10) and handles (45)
        act('recommend_rollback', False,
            minutes=np.where(rec_ok > 0, 6.0, 61.0), human=np.where(rec_ok > 0, 2.0, 57.0),
            fix=np.array([.95, .97, .97, .97, .97, .93]), ev=[z.copy()], vis=0.0,
            escalated=1 - rec_ok, kind='recommend'),
        act('restart', True, np.full(K, 2.0), z.copy(),
            fix=np.array([.10, .95, .30, 0, .05, .05]), ev=[np.array([0, 0, 0, .60, 0, 0])], vis=0.9),
        act('scale', True, np.full(K, 3.0), z.copy(),
            fix=np.array([.05, .20, .95, 0, .20, 0]), ev=[z.copy()], vis=0.5),
        act('rollback_deploy', True, np.full(K, 6.0), z.copy(),
            fix=np.array([.95, .10, 0, 0, 0, .90]), ev=[np.array([0, 0, 0, .20, 0, 0])], vis=0.3),
        act('escalate', False, np.full(K, 60.0), np.full(K, 45.0),
            fix=np.full(K, .97), ev=[z.copy()], vis=0.0, escalated=np.ones(K), kind='escalate'),
    ]
    return dict(name='IncidentSim', classes=classes, prior=prior, sig=sig, dmin=dmin, acts=acts,
                cm=12.0, unres=900.0, recur=1400.0, ev_names=['data_loss'],
                ev_cost=np.array([26000.0]), d=np.array([0.004]), esc_index=4)


def storagesim():
    K = 5  # flap, disk, partition, unfound, slow
    classes = ['flap', 'disk', 'partition', 'unfound', 'slow']
    prior = np.array([0.30, 0.25, 0.15, 0.10, 0.20])                 # FIXED
    sig = np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1], [0, 1, 0, 0]])  # SPEC (health, perf, PG, SMART)
    dmin = np.full(4, 3.0)                                            # FIXED
    z = np.zeros(K)
    acts = [
        act('wait', False, np.full(K, 25.0), z.copy(), fix=np.array([.60, 0, .50, .70, .20]),
            ev=[z.copy(), z.copy()], vis=0.0, kind='read'),
        act('restart_device', True, np.full(K, 4.0), z.copy(), fix=np.array([.85, .10, .10, .10, .30]),
            ev=[z.copy(), np.full(K, .02)], vis=0.9),                 # FIXED small availability risk
        act('markout_rebalance', True, np.full(K, 8.0), z.copy(), fix=np.array([.20, .95, 0, 0, 0]),
            ev=[z.copy(), np.array([.02, .02, .25, .25, .40])], vis=0.5),
        act('throttle_clients', True, np.full(K, 3.0), z.copy(), fix=np.array([0, 0, 0, 0, .90]),
            ev=[z.copy(), np.array([.15, .15, .15, .15, 0])], vis=0.5),
        act('mark_unfound_lost', True, np.full(K, 2.0), z.copy(), fix=np.array([0, 0, 0, .10, 0]),
            ev=[np.array([0, 0, .10, .90, 0]), z.copy()], vis=1.0),
        act('escalate', False, np.full(K, 65.0), np.full(K, 50.0), fix=np.full(K, .97),
            ev=[z.copy(), z.copy()], vis=0.0, escalated=np.ones(K), kind='escalate'),
    ]
    return dict(name='StorageSim', classes=classes, prior=prior, sig=sig, dmin=dmin, acts=acts,
                cm=12.0, unres=900.0, recur=1400.0, ev_names=['data_loss', 'availability'],
                ev_cost=np.array([40000.0, 3000.0]), d=np.array([0.002, 0.02]), esc_index=5)


def clustersim():
    K = 6  # gpu, software, host, network, hang, sdc
    classes = ['gpu', 'software', 'host', 'network', 'hang', 'sdc']
    counts = np.array([262, 56, 46, 42, 7, 6], float)                 # SPEC (grouped Llama 3 interruptions)
    prior = counts / counts.sum()
    sig = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1]])  # FIXED (gpu_health, sw_log, fabric, integrity)
    dmin = np.full(4, 5.0)                                            # FIXED
    z = np.zeros(K)
    cm = 16384 * 2.0 / 60.0                                           # SPEC: ~$546/min
    acts = [
        act('restart_latest', True, np.full(K, 20.0), z.copy(), fix=np.array([.10, .10, .30, .30, .90, 0]),
            ev=[np.array([0, 0, 0, 0, 0, .50])], vis=0.9),
        act('drain_restart', True, np.full(K, 45.0), z.copy(), fix=np.array([.95, .05, .90, .40, .30, 0]),
            ev=[np.array([0, 0, 0, 0, 0, .40])], vis=0.8),
        act('rollback_software', True, np.full(K, 30.0), z.copy(), fix=np.array([0, .90, 0, 0, .20, 0]),
            ev=[np.array([0, 0, 0, 0, 0, .30])], vis=0.7),
        act('reroute_network', True, np.full(K, 25.0), z.copy(), fix=np.array([0, 0, .10, .90, .50, 0]),
            ev=[np.array([0, 0, 0, 0, 0, .30])], vis=0.7),
        act('verified_rollback', True, np.full(K, 100.0), np.full(K, 10.0),
            fix=np.array([.60, .50, .50, .50, .50, .95]), ev=[z.copy()], vis=0.5),  # FIXED vis
        act('escalate', False, np.full(K, 75.0), np.full(K, 60.0), fix=np.full(K, .97),
            ev=[z.copy()], vis=0.0, escalated=np.ones(K), kind='escalate'),
    ]
    return dict(name='ClusterSim', classes=classes, prior=prior, sig=sig, dmin=dmin, acts=acts,
                cm=cm, unres=60 * cm, recur=60 * cm, ev_names=['corruption'],
                ev_cost=np.array([2880 * cm]), d=np.array([0.002]), esc_index=5)


ENVS = {'incident': incidentsim, 'storage': storagesim, 'cluster': clustersim}
