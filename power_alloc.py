"""
power_alloc.py
Power split policies. Paper-compatible: proportional per AP among its served UEs.
"""

import numpy as np

def proportional(env, A):
    """Per-AP proportional allocation by large-scale gains."""
    K, M = env.K, env.M
    P = np.zeros((K, M), dtype=np.float64)
    G = env.channel_gains
    for m in range(M):
        users = np.nonzero(A[:, m])[0]
        if users.size == 0:
            continue
        tot = float(np.sum(G[users, m]))
        if tot > 0:
            P[users, m] = (G[users, m] / tot) * env.P_max
    return P
