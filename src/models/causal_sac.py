"""SAC actor-critic on top of the causal world model.

Mirrors the architecture of `edu-rl-agent/src/agent/sac_lagrangian.py`
(Actor + twin Critics + auto temperature + Lagrangian multipliers) but
swaps the Bellman target: instead of using the observational E[s'|s,a]
from a replay buffer, the target uses the do-calculus expectation
E[s'|do(a)] via `InterventionalBellman.predict_do`.

A parallel "observational" mode is exposed so `confounding_analysis.py`
can train an identical agent that uses the observational world model
target — the comparison isolates the effect of the SCM backdoor
adjustment on the learned policy.

Outputs:
  - results/checkpoints/causal_sac.pt
  - results/causal_sac/results.json
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.causal_world_model import (
    CausalWorldModel,
    _sample_scm_transitions,
)
from models.interventional_bellman import InterventionalBellman
from utils.scm_loader import (
    ACTION_TO_SCM_VAR,
    adjacency_off_graph_mask,
    load_scm,
)

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO / "results" / "checkpoints"
RESULTS_DIR = REPO / "results" / "causal_sac"

LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


# --------------------------------------------------------------------------- #
# Networks (compact, matching the reference 256-d MLP topology)
# --------------------------------------------------------------------------- #


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                  action_low: float = -1.0, action_high: float = 1.0):
        super().__init__()
        self.action_dim = action_dim
        self.action_low = action_low
        self.action_high = action_high
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.head_mean = nn.Linear(hidden_dim, action_dim)
        self.head_log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor):
        h = self.body(state)
        mean = self.head_mean(h)
        log_std = self.head_log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x = normal.rsample()
        a_tanh = torch.tanh(x)
        log_prob = normal.log_prob(x) - torch.log(1 - a_tanh.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        scale = (self.action_high - self.action_low) / 2.0
        offset = (self.action_high + self.action_low) / 2.0
        action = a_tanh * scale + offset
        return action, log_prob

    @torch.no_grad()
    def sample_action(self, state: torch.Tensor, deterministic: bool = False):
        mean, log_std = self.forward(state)
        if deterministic:
            a_tanh = torch.tanh(mean)
        else:
            std = log_std.exp()
            a_tanh = torch.tanh(mean + std * torch.randn_like(mean))
        scale = (self.action_high - self.action_low) / 2.0
        offset = (self.action_high + self.action_low) / 2.0
        return a_tanh * scale + offset


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        def _q():
            return nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.q1 = _q()
        self.q2 = _q()

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


# --------------------------------------------------------------------------- #
# Reward
# --------------------------------------------------------------------------- #


def _scm_reward(s_next: torch.Tensor, scm: dict) -> torch.Tensor:
    """Reward = increase in (math + ELA) achievement minus chronic-absenteeism.

    Operates on the 14-d SCM-variable state.
    """
    vi = scm["var_index"]
    math_j = vi.get("caaspp_math_met_pct")
    ela_j = vi.get("caaspp_ela_met_pct")
    abs_j = vi.get("chronic_absenteeism_rate")
    grad_j = vi.get("graduation_count")
    r = torch.zeros(s_next.shape[0], 1, device=s_next.device)
    if math_j is not None:
        r = r + s_next[:, math_j:math_j+1]
    if ela_j is not None:
        r = r + s_next[:, ela_j:ela_j+1]
    if abs_j is not None:
        r = r - 0.5 * s_next[:, abs_j:abs_j+1]
    if grad_j is not None:
        r = r + 0.5 * s_next[:, grad_j:grad_j+1]
    return r


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class CausalSAC:
    """SAC agent whose critic target uses the interventional Bellman.

    Set `mode='observational'` to use the world model's plain
    transition_mean (no backdoor adjustment) for ablation.
    """

    def __init__(self, world_model: CausalWorldModel, scm: dict,
                  mode: str = "causal",
                  action_low: float = -1.0, action_high: float = 1.0,
                  hidden_dim: int = 128,
                  lr: float = 3e-4,
                  gamma: float = 0.95,
                  tau: float = 0.005,
                  device: Optional[torch.device] = None):
        if mode not in ("causal", "observational"):
            raise ValueError(f"mode must be 'causal' or 'observational', got {mode!r}")
        self.mode = mode
        self.device = device or torch.device("cpu")
        self.wm = world_model.to(self.device).eval()
        for p in self.wm.parameters():
            p.requires_grad = False
        self.scm = scm

        state_dim = world_model.state_dim
        action_dim = world_model.action_dim
        self.action_low = action_low
        self.action_high = action_high
        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(state_dim, action_dim, hidden_dim,
                              action_low=action_low, action_high=action_high).to(self.device)
        self.critic = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_critic = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad = False

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)

        # Lagrange multipliers (kept here for parity with the reference,
        # though we have no constraint stream during synthetic training).
        self.constraint_keys = ["budget_constraint",
                                  "equity_floor_constraint",
                                  "rawlsian_floor_constraint"]
        self.lambdas = {k: 0.0 for k in self.constraint_keys}

        self.bellman = InterventionalBellman(self.wm, scm=scm, n_mc=2,
                                                  device=self.device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    # ------------------------------------------------------------------ #
    # one update step
    # ------------------------------------------------------------------ #

    def update(self, s: torch.Tensor, a: torch.Tensor, sp_obs: torch.Tensor) -> dict:
        """Single SAC update step. (s, a, sp_obs) are 32-row mini-batches.

        Reward is computed from the world model's transition under `s, a`.
        TD target uses the interventional or observational next-state per
        `self.mode`.
        """
        device = self.device
        s = s.to(device); a = a.to(device); sp_obs = sp_obs.to(device)

        # ---- reward via WM (no buffer needed) ----
        with torch.no_grad():
            sp_pred = self.wm.transition_mean(s, a)
            r = _scm_reward(sp_pred, self.scm)
            done = torch.zeros_like(r)

        # ---- TD target: causal vs observational ----
        with torch.no_grad():
            if self.mode == "causal":
                sp_target = self.bellman.predict_do(s, a, action_idx=None)
            else:
                sp_target = sp_pred
            a_next, lp_next = self.actor.sample(sp_target)
            tq1, tq2 = self.target_critic(sp_target, a_next)
            target_q = torch.min(tq1, tq2) - self.alpha.detach() * lp_next
            y = r + (1.0 - done) * self.gamma * target_q

        q1, q2 = self.critic(s, a)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(); loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.opt_critic.step()

        # ---- actor ----
        a_pi, lp_pi = self.actor.sample(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi)
        loss_actor = (self.alpha.detach() * lp_pi - q_pi).mean()
        self.opt_actor.zero_grad(); loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.opt_actor.step()

        # ---- temperature ----
        loss_alpha = -(self.log_alpha * (lp_pi.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(); loss_alpha.backward()
        self.opt_alpha.step()

        # ---- soft target ----
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(1 - self.tau); tp.data.add_(self.tau * p.data)

        return {
            "loss_q": float(loss_q.item()),
            "loss_actor": float(loss_actor.item()),
            "alpha": float(self.alpha.detach().item()),
            "q_mean": float(q_pi.mean().item()),
            "reward_mean": float(r.mean().item()),
        }

    # ------------------------------------------------------------------ #

    def save(self, path: Path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "lambdas": self.lambdas,
            "mode": self.mode,
        }, path)

    @torch.no_grad()
    def recommend(self, s: torch.Tensor) -> torch.Tensor:
        """Deterministic policy action used for confounding analysis."""
        return self.actor.sample_action(s, deterministic=True)


# --------------------------------------------------------------------------- #
# Training driver (synthetic SCM-consistent rollouts)
# --------------------------------------------------------------------------- #


def _train_one_agent(world_model: CausalWorldModel, scm: dict, mode: str,
                       n_steps: int, batch_size: int = 64,
                       seed: int = 0) -> tuple[CausalSAC, list[dict]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    s_pool, a_pool, sp_pool = _sample_scm_transitions(scm, batch_size * 16, 5, rng)
    s_t = torch.from_numpy(s_pool); a_t = torch.from_numpy(a_pool); sp_t = torch.from_numpy(sp_pool)

    agent = CausalSAC(world_model, scm, mode=mode)
    metrics: list[dict] = []
    n = s_t.shape[0]
    for step in range(n_steps):
        idx = torch.randperm(n)[:batch_size]
        m = agent.update(s_t[idx], a_t[idx], sp_t[idx])
        if step % max(1, n_steps // 5) == 0 or step == n_steps - 1:
            log.info("  [%s] step %4d/%d  loss_q=%.3f  loss_a=%.3f  q=%.3f  r=%.3f  α=%.3f",
                          mode, step, n_steps, m["loss_q"], m["loss_actor"],
                          m["q_mean"], m["reward_mean"], m["alpha"])
        metrics.append(m)
    return agent, metrics


def run(fast: bool = False) -> dict:
    """Train a causal SAC on top of the previously-fine-tuned WM."""
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    scm = load_scm()
    off_mask = adjacency_off_graph_mask(scm)

    # Load fine-tuned WM checkpoint if present, else fall back to fresh.
    ckpt = CHECKPOINT_DIR / "causal_world_model.pt"
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=5, hidden_dim=64, off_graph_mask=off_mask,
    )
    if ckpt.exists():
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        wm.load_state_dict(sd["state_dict"])
        log.info("loaded causal_world_model from %s", ckpt)
    else:
        log.warning("no fine-tuned WM at %s -- using fresh weights", ckpt)

    n_steps = 1000 if fast else 5000
    agent, metrics = _train_one_agent(wm, scm, mode="causal",
                                            n_steps=n_steps, batch_size=64, seed=42)

    out_path = CHECKPOINT_DIR / "causal_sac.pt"
    agent.save(out_path)

    final_metrics = metrics[-1] if metrics else {}
    results = {
        "n_steps": int(n_steps),
        "final_loss_q": float(final_metrics.get("loss_q", float("nan"))),
        "final_loss_actor": float(final_metrics.get("loss_actor", float("nan"))),
        "final_q_mean": float(final_metrics.get("q_mean", float("nan"))),
        "final_reward_mean": float(final_metrics.get("reward_mean", float("nan"))),
        "checkpoint": str(out_path),
        "duration_s": round(time.time() - t0, 2),
        "fast": bool(fast),
        "mode": "causal",
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(fast=True), indent=2))
