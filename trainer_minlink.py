# trainer_minlink.py
"""
Train/evaluate minLink with demand β. Accepts Nt and enables MRT array gain in env.
"""

import numpy as np
from env_cf import CellFreeMIMOEnvironment
from power_alloc import proportional
from ppo_minlink import PPOAgent, compute_gae


def _normalize_gains(g):
    gmax = np.max(g)
    return g / gmax if gmax > 0 else g

def _build_state(env, se=None):
    gains = _normalize_gains(env.channel_gains).flatten().astype(np.float32)
    if se is None:
        se = np.zeros(env.K, dtype=np.float32)
    se_norm = (se / 10.0).astype(np.float32)
    return np.concatenate([gains, se_norm], dtype=np.float32)

def _ensure_one_ap_per_user(A, gains):
    A = A.copy()
    K, M = A.shape
    for k in range(K):
        if A[k].sum() == 0:
            A[k, int(np.argmax(gains[k]))] = 1
    return A

def _count_links(A):
    return int(np.sum(A))

def _minlink_reward(se, A, beta, penalty=2.0):
    K = len(se)
    deficits = np.maximum(0.0, beta - se)
    if np.any(deficits > 0):
        return -penalty * float(np.sum(deficits) / (beta * K + 1e-8))
    used = float(np.sum(A)); max_used = float(A.size)
    return -(used / max_used + 1e-8)


def train_minlink_for_K(M, K, beta, episodes=1500, batch_size=256, seed=0, device="cpu", Nt=10):
    """
    Train a PPO agent for a given (M, K, beta, Nt). Returns the trained agent.
    """
    env = CellFreeMIMOEnvironment(
        M=M, K=K, Nt=Nt, area_size=300.0, fc=2e9,
        path_loss_exp=2.0, shadow_var=6.0, noise_var=1e-8, P_max=1.0,
        rng_seed=seed,
        use_array_gain_on_signal=True,    # enable MRT array gain ×Nt
        harden_shadow_with_nt=False       # set True if you want hardening proxy
    )

    state_dim = K * M + K
    action_dim = K * M
    agent = PPOAgent(state_dim, action_dim, device=device, lr=3e-4,
                     gamma=0.0, gae_lambda=1.0, clip_eps=0.2, epochs=10, batch_size=batch_size)

    buf = {"obs": [], "act": [], "logp": [], "rews": [], "v": []}

    for ep in range(episodes):
        env.reset()
        s = _build_state(env, se=None)
        a_vec, logp, v = agent.act(s, stochastic=True)
        A = a_vec.reshape(K, M).astype(np.int8)
        A = _ensure_one_ap_per_user(A, env.channel_gains)
        P = proportional(env, A)

        se, _, _ = env.step(A, P, return_obs=False)
        r = _minlink_reward(se, A, beta=beta)

        buf["obs"].append(s); buf["act"].append(a_vec); buf["logp"].append(logp)
        buf["v"].append(v);   buf["rews"].append(r)

        if (ep + 1) % batch_size == 0:
            adv, ret = compute_gae(buf["rews"], buf["v"], gamma=0.0, lmbda=1.0)
            agent.update({
                "obs": np.array(buf["obs"], dtype=np.float32),
                "act": np.array(buf["act"], dtype=np.float32),
                "logp": np.array(buf["logp"], dtype=np.float32),
                "v":   np.array(buf["v"],   dtype=np.float32).reshape(-1, 1),
                "adv": adv, "ret": ret
            })
            buf = {"obs": [], "act": [], "logp": [], "rews": [], "v": []}

    return agent


def evaluate_links(agent, M, K, beta, trials=200, seed=123, Nt=10):
    """
    Evaluate average number of active AP–UE links and % of realizations meeting beta.
    """
    env = CellFreeMIMOEnvironment(M=M, K=K, Nt=Nt, rng_seed=seed,
                                  use_array_gain_on_signal=True)
    total_links, meet_ratio = 0, 0.0

    for _ in range(trials):
        env.reset()
        s = _build_state(env, se=None)
        a_vec, _, _ = agent.act(s, stochastic=False)
        A = a_vec.reshape(K, M).astype(np.int8)
        A = _ensure_one_ap_per_user(A, env.channel_gains)
        P = proportional(env, A)
        se, _, _ = env.step(A, P, return_obs=False)
        total_links += _count_links(A)
        meet_ratio += float(np.all(se >= beta))

    return total_links / trials, meet_ratio / trials
