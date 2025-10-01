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
    for m in range(M):    """
    power_alloc.py
    Power split policies. Paper-compatible: proportional per AP among its served UEs.
    
    How this file works with the rest of the code:
    - This file provides power allocation policies for cell-free MIMO simulations.
    - The main function, proportional, is called by other scripts or agents to compute
      how each AP should split its transmit power among the users it serves.
    - It uses the current environment's channel gains to allocate power in a way that is
      proportional to each user's large-scale gain from the AP.
    - The resulting power allocation matrix can be passed to the environment's step() or sinr()
      methods to evaluate performance.
    """
    
    import numpy as np
    
    def proportional(env, A):
        """
        Per-AP proportional allocation by large-scale gains.
    
        Args:
            env: The CellFreeMIMOEnvironment instance (provides channel gains and P_max).
            A: Association matrix [K, M], where A[k, m]=1 if AP m serves user k.
    
        Returns:
            P: Power allocation matrix [K, M], where P[k, m] is the power AP m gives to user k.
        """
        K, M = env.K, env.M
        P = np.zeros((K, M), dtype=np.float64)  # Initialize power allocation matrix
        G = env.channel_gains                   # Get large-scale channel gains [K, M]
        for m in range(M):
            users = np.nonzero(A[:, m])[0]      # Find users served by AP m
            if users.size == 0:
                continue                        # Skip APs that serve no users
            tot = float(np.sum(G[users, m]))    # Total gain for all served users at AP m
            if tot > 0:
                # Allocate power to each user proportional to their gain
                P[users, m] = (G[users, m] / tot) * env.P_max
    return P
