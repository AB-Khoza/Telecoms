"""
ppo_minap.py
PPO for multi-binary actions where the action is the AP on/off vector (length M).
All active APs serve all users (association is broadcast column-wise).
"""

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli


def mlp(in_dim: int, hidden: int = 64, out_dim: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.actor = mlp(state_dim, 64, action_dim)  # logits for M Bernoulli vars
        self.critic = mlp(state_dim, 64, 1)

    def policy_logits(self, x): return self.actor(x)
    def value(self, x): return self.critic(x)  # [B,1]


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.0          # single-step episodes
    gae_lambda: float = 1.0
    clip_eps: float = 0.2
    epochs: int = 10
    batch_size: int = 256
    max_grad_norm: float = 0.5
    device: str = "cpu"


class PPOAPAgent:
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        self.cfg = PPOConfig(**kwargs)
        self.device = torch.device(self.cfg.device)
        self.net = ActorCritic(state_dim, action_dim).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray, stochastic=True):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.net.policy_logits(x).squeeze(0)     # [M]
        dist = Bernoulli(logits=logits)
        a = dist.sample() if stochastic else (torch.sigmoid(logits) > 0.5).float()
        logp = dist.log_prob(a).sum(dim=-1, keepdim=True)
        v = self.net.value(x)
        return a.cpu().numpy().astype(np.float32), float(logp.item()), float(v.item())

    def update(self, buf: dict):
        cfg = self.cfg
        obs   = torch.as_tensor(buf["obs"],  dtype=torch.float32, device=self.device)
        act   = torch.as_tensor(buf["act"],  dtype=torch.float32, device=self.device)
        old_p = torch.as_tensor(buf["logp"], dtype=torch.float32, device=self.device).view(-1, 1)
        ret   = torch.as_tensor(buf["ret"],  dtype=torch.float32, device=self.device).view(-1, 1)
        adv   = torch.as_tensor(buf["adv"],  dtype=torch.float32, device=self.device).view(-1, 1)
        v_old = torch.as_tensor(buf["v"],    dtype=torch.float32, device=self.device).view(-1, 1)

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(cfg.epochs):
            logits = self.net.policy_logits(obs)
            dist = Bernoulli(logits=logits)
            logp = dist.log_prob(act).sum(dim=-1, keepdim=True)
            ratio = torch.exp(logp - old_p)

            p1 = ratio * adv
            p2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            policy_loss = -torch.min(p1, p2).mean()

            v = self.net.value(obs)
            v_clip = v_old + (v - v_old).clamp(-cfg.clip_eps, cfg.clip_eps)
            vf_loss = 0.5 * torch.max((v - ret).pow(2), (v_clip - ret).pow(2)).mean()

            loss = policy_loss + 0.5 * vf_loss
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
            self.opt.step()


def compute_gae(rews, vals, gamma=0.0, lmbda=1.0):
    import numpy as np
    rews = np.asarray(rews, dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)
    T = len(rews); adv = np.zeros(T, np.float32); last = 0.0
    for t in reversed(range(T)):
        nextv = 0.0 if t == T - 1 else vals[t + 1]
        delta = rews[t] + gamma * nextv - vals[t]
        last = delta + gamma * lmbda * last
        adv[t] = last
    ret = adv + vals
    return adv, ret
