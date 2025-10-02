"""
ppo_minlink.py
PPO for multi-binary actions (minLink). Safe save/load and shape-correct losses.
Fixed to match baseline paper parameters (Table I).
"""

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli


# ------------------------- Models -------------------------
# MLP with 2 hidden layers (matching paper architecture)
def mlp(in_dim: int, hidden: int = 64, out_dim: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )

# ------------------------- Actor-Critic -------------------------
class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int): # action_dim = M*K
        super().__init__()
        self.actor = mlp(state_dim, 64, action_dim)   # logits for Bernoulli per dim
        self.critic = mlp(state_dim, 64, 1)           # scalar value

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        # shape: [B, 1]
        return self.critic(x)


# ------------------------- Agent -------------------------

@dataclass
class PPOConfig:
    lr: float = 0.0003          # Learning rate from paper Table I
    gamma: float = 0.99         # Discount factor from paper Table I (NOT 0!)
    gae_lambda: float = 0.95    # GAE λ from paper Table I (NOT 1!)
    clip_eps: float = 0.2       # PPO clip ε from paper Table I
    epochs: int = 10            # Number of epochs E from paper Table I
    batch_size: int = 64        # Batch size B from paper Table I
    max_grad_norm: float = 0.5  # Gradient clipping
    device: str = "cpu"       


class PPOAgent:
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        cfg = PPOConfig(**kwargs)
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.net = ActorCritic(state_dim, action_dim).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.action_dim = action_dim

    @torch.no_grad()
    def act(self, obs: np.ndarray, stochastic: bool = True):
        """
        Returns: action (np.float32[D] in {0,1}), logp (float), value (float)
        """
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1, S]
        logits = self.net.policy_logits(x).squeeze(0)                                   # [D]
        dist = Bernoulli(logits=logits)

        if stochastic:
            a = dist.sample()                                                           # [D] in {0,1}
        else:
            a = (torch.sigmoid(logits) > 0.5).float()

        logp = dist.log_prob(a).sum(dim=-1, keepdim=True)                               # [1,1]
        v = self.net.value(x)                                                           # [1,1]

        return a.detach().cpu().numpy().astype(np.float32), float(logp.item()), float(v.item())

    def update(self, buf: dict):
        """
        buf keys:
          obs:   [N, S] float32
          act:   [N, D] float32 in {0,1}
          logp:  [N] or [N,1] old log-probs
          v:     [N] or [N,1] old state-values
          adv:   [N] or [N,1]
          ret:   [N] or [N,1]
        """
        cfg = self.cfg

        obs   = torch.as_tensor(buf["obs"],  dtype=torch.float32, device=self.device)
        act   = torch.as_tensor(buf["act"],  dtype=torch.float32, device=self.device)
        old_p = torch.as_tensor(buf["logp"], dtype=torch.float32, device=self.device).view(-1, 1)
        ret   = torch.as_tensor(buf["ret"],  dtype=torch.float32, device=self.device).view(-1, 1)
        adv   = torch.as_tensor(buf["adv"],  dtype=torch.float32, device=self.device).view(-1, 1)
        v_old = torch.as_tensor(buf["v"],    dtype=torch.float32, device=self.device).view(-1, 1)

        # Normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(cfg.epochs):
            # Policy
            logits = self.net.policy_logits(obs)                 # [N, D]
            dist = Bernoulli(logits=logits)
            logp = dist.log_prob(act).sum(dim=-1, keepdim=True)  # [N,1]
            ratio = torch.exp(logp - old_p)                      # [N,1]

            p1 = ratio * adv
            p2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            policy_loss = -torch.min(p1, p2).mean()

            # Value with clipping
            v = self.net.value(obs)                              # [N,1]
            v_clip = v_old + (v - v_old).clamp(-cfg.clip_eps, cfg.clip_eps)
            vf_loss = 0.5 * torch.max((v - ret).pow(2), (v_clip - ret).pow(2)).mean()

            loss = policy_loss + 0.5 * vf_loss

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
            self.opt.step()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.net.value(x).item())

    # --------- Safe save/load (state_dicts only) ---------

    def save(self, path: str):
        torch.save({
            "model": self.net.state_dict(),
            "optim": self.opt.state_dict(),
            "cfg":  self.cfg.__dict__,
        }, path)

    def load(self, path: str, strict: bool = True):
        ckpt = torch.load(path, weights_only=True, map_location=self.device)
        self.net.load_state_dict(ckpt["model"], strict=strict)
        self.opt.load_state_dict(ckpt["optim"])
        # cfg is optional to restore; we keep current runtime cfg.


# ------------------------- GAE (using paper parameters) -------------------------

def compute_gae(rews, vals, gamma: float = 0.99, lmbda: float = 0.95):
    """
    GAE with paper parameters (Table I): gamma=0.99, lambda=0.95
    Inputs are Python lists/np.arrays of length T.
    Returns (adv, ret) as np.float32 arrays of shape [T].
    """
    rews = np.asarray(rews, dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)

    T = len(rews)
    adv = np.zeros(T, dtype=np.float32)
    lastgaelam = 0.0
    for t in reversed(range(T)):
        nextv = 0.0 if t == T - 1 else vals[t + 1]
        delta = rews[t] + gamma * nextv - vals[t]
        lastgaelam = delta + gamma * lmbda * lastgaelam
        adv[t] = lastgaelam
    ret = adv + vals
    return adv.astype(np.float32), ret.astype(np.float32)