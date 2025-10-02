# trainer_minap.py
"""
Train/evaluate minAP with demand β (AP on/off). Accepts Nt and enables MRT array gain.
"""

import numpy as np
from env_cf import CellFreeMIMOEnvironment
from power_alloc import proportional
from ppo_minap import PPOAPAgent, compute_gae


def _normalize_gains(g):
    gmax = np.max(g)
    return g / gmax if gmax > 0 else g

def _build_state(env, se=None):
    gains = _normalize_gains(env.channel_gains).flatten().astype(np.float32)
    if se is None:
        se = np.zeros(env.K, dtype=np.float32)
    se_norm = (se / 10.0).astype(np.float32)
    return np.concatenate([gains, se_norm], dtype=np.float32)

def _minap_reward(se, active_mask, K, beta, penalty=2.0):
    deficits = np.maximum(0.0, beta - se)
    if np.any(deficits > 0):
        return -penalty * float(np.sum(deficits) / (beta * len(se) + 1e-8))
    used = float(np.sum(active_mask))
    return -(used / len(active_mask) + 1e-8)

def _vector_to_association(active_mask, K):
    return np.tile(active_mask.reshape(1, -1), (K, 1)).astype(np.int8)


def train_minap_for_K(M, K, beta, episodes=1500, batch_size=256, seed=0, device="cpu", Nt=10):
    env = CellFreeMIMOEnvironment(
        M=M, K=K, Nt=Nt, rng_seed=seed,
        use_array_gain_on_signal=True,
        harden_shadow_with_nt=False
    )

    state_dim = K * M + K
    action_dim = M  # AP on/off
    agent = PPOAPAgent(state_dim, action_dim, device=device, lr=3e-4,
                       gamma=0.0, gae_lambda=1.0, clip_eps=0.2, epochs=10, batch_size=batch_size)

    buf = {"obs": [], "act": [], "logp": [], "rews": [], "v": []}

    for ep in range(episodes):
        env.reset()
        s = _build_state(env, se=None)
        a_vec, logp, v = agent.act(s, stochastic=True)   # [M] in {0,1}
        active_mask = a_vec.astype(np.int8)
        if active_mask.sum() == 0:
            active_mask[np.argmax(np.sum(env.channel_gains, axis=0))] = 1

        A = _vector_to_association(active_mask, K)
        P = proportional(env, A)

        se, _, _ = env.step(A, P, return_obs=False)
        r = _minap_reward(se, active_mask, K, beta)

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


def evaluate_links_minap(agent, M, K, beta, trials=200, seed=123, Nt=10):
    env = CellFreeMIMOEnvironment(M=M, K=K, Nt=Nt, rng_seed=seed,
                                  use_array_gain_on_signal=True)
    total_links, meet_ratio = 0, 0.0

    for _ in range(trials):
        env.reset()
        s = _build_state(env, se=None)
        a_vec, _, _ = agent.act(s, stochastic=False)   # greedy
        active_mask = a_vec.astype(np.int8)
        if active_mask.sum() == 0:
            active_mask[np.argmax(np.sum(env.channel_gains, axis=0))] = 1

        A = _vector_to_association(active_mask, K)
        P = proportional(env, A)
        se, _, _ = env.step(A, P, return_obs=False)

        total_links += int(K * active_mask.sum())   # links = K × (#active APs)
        meet_ratio += float(np.all(se >= beta))

    return total_links / trials, meet_ratio / trials
