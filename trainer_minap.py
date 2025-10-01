# trainer_minap.py
"""
minAP (AP on/off) with EXACT sparse reward (paper Eq. 19).
Action: M Bernoulli vector 'active_mask' -> active AP set.
Association: all active APs serve all UEs (columns set to 1).
Reward:
  r = M - sum(active_mask)   if all(SE_k >= beta)   else 0.
"""

import numpy as np
from env_cf import CellFreeMIMOEnvironment
from power_alloc import proportional
from ppo_minap import PPOAPAgent, compute_gae


# ------------------------- utils -------------------------

def _normalize_gains(g: np.ndarray) -> np.ndarray:
    gmax = np.max(g)
    return g / gmax if gmax > 0 else g

def _build_state(env: CellFreeMIMOEnvironment, se: np.ndarray | None) -> np.ndarray:
    """
    State = [normalized channel gains (K*M), SE vector (K)].
    """
    gains_norm = _normalize_gains(env.channel_gains).astype(np.float32).reshape(-1)
    if se is None:
        se_vec = np.zeros(env.K, dtype=np.float32)
    else:
        se_vec = se.astype(np.float32)
    return np.concatenate([gains_norm, se_vec], dtype=np.float32)

def _ensure_one_active_ap(active_mask: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """
    Ensure at least one AP is active; if none, activate the AP with the
    largest total gain over all UEs.
    """
    active_mask = active_mask.copy()
    if active_mask.sum() == 0:
        # Sum gains across users for each AP and pick the best
        m_star = int(np.argmax(gains.sum(axis=0)))
        active_mask[m_star] = 1
    return active_mask

def _active_to_association(active_mask: np.ndarray, K: int) -> np.ndarray:
    """
    Expand M-length active mask to association matrix A [K, M]
    where every active AP serves all UEs.
    """
    M = active_mask.size
    A = np.zeros((K, M), dtype=np.int8)
    cols = np.where(active_mask > 0.5)[0]
    if cols.size > 0:
        A[:, cols] = 1
    return A


# ------------------------- sparse reward (paper Eq. 19) -------------------------

def _reward_minap_sparse(se: np.ndarray, active_mask: np.ndarray, beta: float) -> float:
    """
    r = M - sum(active_mask)  if all(SE_k >= beta)  else 0
    """
    return float(active_mask.size - active_mask.sum()) if np.all(se >= beta) else 0.0


# ------------------------- training -------------------------

def train_minap_for_K(
    M: int,
    K: int,
    beta: float,
    episodes: int = 1500,
    batch_size: int = 256,
    seed: int = 0,
    device: str = "cpu",
    Nt: int = 10,
):
    """
    Train PPO agent for minAP under EXACT sparse reward.
    Returns the trained agent.
    """
    env = CellFreeMIMOEnvironment(
        M=M, K=K, Nt=Nt, rng_seed=seed,
        use_array_gain_on_signal=True, harden_shadow_with_nt=False
    )

    state_dim = K * M + K
    action_dim = M
    agent = PPOAPAgent(
        state_dim, action_dim,
        device=device, lr=3e-4, gamma=0.0, gae_lambda=1.0,
        clip_eps=0.2, epochs=10, batch_size=batch_size
    )

    buf = {"obs": [], "act": [], "logp": [], "rews": [], "v": []}

    for ep in range(episodes):
        env.reset()
        s0 = _build_state(env, se=None)

        # Agent proposes AP on/off decisions
        a_vec, logp, vpred = agent.act(s0, stochastic=True)     # shape [M] in {0,1}
        active_mask = a_vec.astype(np.int8)
        active_mask = _ensure_one_active_ap(active_mask, env.channel_gains)

        # Association & power allocation
        A = _active_to_association(active_mask, K)
        P = proportional(env, A)

        # User SEs and sparse reward (Eq. 19)
        se, _, _ = env.step(A, P, return_obs=False)
        r = _reward_minap_sparse(se, active_mask, beta)

        # Buffer single-step transition
        buf["obs"].append(s0)
        buf["act"].append(a_vec.astype(np.float32))
        buf["logp"].append(logp)
        buf["rews"].append(r)
        buf["v"].append(vpred)

        # PPO update
        if len(buf["obs"]) >= batch_size:
            rews = np.array(buf["rews"], dtype=np.float32)
            vals = np.array(buf["v"],    dtype=np.float32)

            adv, ret = compute_gae(rews, vals, 0.0, 1.0)

            agent.update({
                "obs":  np.array(buf["obs"],  dtype=np.float32),
                "act":  np.array(buf["act"],  dtype=np.float32),
                "logp": np.array(buf["logp"], dtype=np.float32),
                "v":    np.array(buf["v"],    dtype=np.float32).reshape(-1, 1),
                "adv":  adv,
                "ret":  ret,
            })
            buf = {"obs": [], "act": [], "logp": [], "rews": [], "v": []}

    return agent


# ------------------------- evaluation -------------------------

def evaluate_links_minap(
    agent,
    M: int,
    K: int,
    beta: float,
    trials: int = 200,
    seed: int = 123,
    Nt: int = 10,
):
    """
    Evaluate average #active links (= K * #active APs) and success ratio.
    """
    env = CellFreeMIMOEnvironment(
        M=M, K=K, Nt=Nt, rng_seed=seed,
        use_array_gain_on_signal=True, harden_shadow_with_nt=False
    )

    total_links = 0
    meet_ratio = 0.0

    for _ in range(trials):
        env.reset()
        s = _build_state(env, se=None)
        a_vec, _, _ = agent.act(s, stochastic=False)
        active_mask = a_vec.astype(np.int8)
        active_mask = _ensure_one_active_ap(active_mask, env.channel_gains)

        A = _active_to_association(active_mask, K)
        P = proportional(env, A)
        se, _, _ = env.step(A, P, return_obs=False)

        total_links += int(K * active_mask.sum())   # links = K × (#active APs)
        meet_ratio += float(np.all(se >= beta))

    return total_links / trials, meet_ratio / trials
