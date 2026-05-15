"""SCM-regularized world model (Phase B).

Adds a Jacobian-zeroing regularizer to the Layer-5-style ensemble: for
every (i, j) where the SCM adjacency declares NO causal edge (i->j), we
penalize |∂s'_j / ∂s_i| toward zero. The intuition: a transition model
that respects the discovered DAG can only propagate state through edges
the Layer-2 SCM identified.

Because the Layer-5 ensemble operates on a 128-d Layer-4 latent and the
SCM is 14-d, we fine-tune a fresh small ensemble that lives directly in
the 14-d SCM-variable space and treats action proxies as direct
interventions on their target SCM nodes. This keeps Jacobian shape
(14, 14) matched to the adjacency natively.

Inputs:
  - SCM adjacency + var names (via utils.scm_loader)
  - Optional: Layer 5 checkpoint (loaded for provenance metadata only)

Outputs:
  - results/checkpoints/causal_world_model.pt  (state_dict + arch)
  - results/causal_world_model/results.json
      {n_jacobian_zeroed, n_off_graph_edges, frac_zeroed,
       val_loss_before, val_loss_after}
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.scm_loader import (
    ACTION_TO_SCM_VAR,
    adjacency_off_graph_mask,
    load_scm,
)

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO / "results" / "checkpoints"
RESULTS_DIR = REPO / "results" / "causal_world_model"


# --------------------------------------------------------------------------- #
# Small SCM-space transition ensemble
# --------------------------------------------------------------------------- #


class _CausalEnsembleMember(nn.Module):
    """f_θ : (s_t, a_t) -> (μ, log σ²) over s_{t+1} for a 14-d SCM state."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        in_dim = state_dim + action_dim
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.head_mu = nn.Linear(hidden_dim, state_dim)
        self.head_lv = nn.Linear(hidden_dim, state_dim)
        self.log_var_min = -8.0
        self.log_var_max = 0.5

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        h = self.body(x)
        mu = self.head_mu(h)
        lv_raw = self.head_lv(h)
        lv = self.log_var_min + (self.log_var_max - self.log_var_min) * torch.sigmoid(lv_raw)
        return mu, lv

    def nll(self, s, a, sp):
        mu, lv = self(s, a)
        inv_var = torch.exp(-lv)
        return (0.5 * (lv + (sp - mu) ** 2 * inv_var)).mean()


class CausalWorldModel(nn.Module):
    """Ensemble of 5 SCM-space transition members.

    `transition_mean(s, a)` returns the ensemble-mean next state used by
    the do-calculus Bellman target. Provides:
      - ensemble_loss(s, a, sp): mean NLL across members
      - jacobian_off_graph_penalty(s_batch, a_batch): regularizer that
        penalizes Jacobian entries off the SCM adjacency
    """

    def __init__(self, state_dim: int = 14, action_dim: int = 5,
                  ensemble_size: int = 5, hidden_dim: int = 64,
                  off_graph_mask: Optional[np.ndarray] = None):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ensemble_size = ensemble_size
        self.members = nn.ModuleList([
            _CausalEnsembleMember(state_dim, action_dim, hidden_dim)
            for _ in range(ensemble_size)
        ])
        if off_graph_mask is None:
            off_graph_mask = np.ones((state_dim, state_dim), dtype=bool)
            np.fill_diagonal(off_graph_mask, False)  # diagonal always allowed
        # Stored as float tensor (S, S) where 1.0 = off-graph (penalize)
        self.register_buffer(
            "off_graph_mask",
            torch.as_tensor(off_graph_mask.astype(np.float32))
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        means, log_vars = [], []
        for m in self.members:
            mu, lv = m(state, action)
            means.append(mu); log_vars.append(lv)
        return torch.stack(means, dim=0), torch.stack(log_vars, dim=0)

    def transition_mean(self, state: torch.Tensor, action: torch.Tensor):
        means, _ = self(state, action)
        return means.mean(dim=0)

    def predict(self, state: torch.Tensor, action: torch.Tensor):
        means, log_vars = self(state, action)
        return means.mean(dim=0), means.var(dim=0, unbiased=False), torch.exp(log_vars).mean(dim=0)

    def ensemble_loss(self, s, a, sp):
        losses = [m.nll(s, a, sp) for m in self.members]
        return torch.stack(losses).mean()

    # ------------------------------------------------------------------ #
    # Jacobian penalty
    # ------------------------------------------------------------------ #

    def jacobian_off_graph_penalty(self, s_batch: torch.Tensor,
                                       a_batch: torch.Tensor,
                                       n_samples: int = 50) -> tuple[torch.Tensor, dict]:
        """Penalize ∂s'/∂s entries where the SCM declares no edge.

        Samples up to `n_samples` rows from the batch, computes the
        ensemble-mean Jacobian per sample, and averages |J|·off_graph_mask.
        Also returns diagnostics on how many off-graph entries are
        already below the 1e-3 sparsity threshold.
        """
        B = s_batch.shape[0]
        if B > n_samples:
            idx = torch.randperm(B, device=s_batch.device)[:n_samples]
            s_batch = s_batch[idx]
            a_batch = a_batch[idx]
        # Use functional Jacobian per sample for clarity + memory.
        penalty = s_batch.new_zeros(())
        abs_off_sum = 0.0
        n_zeroed = 0
        n_off = int(self.off_graph_mask.sum().item())
        n_samples_actual = s_batch.shape[0]
        for i in range(n_samples_actual):
            s_i = s_batch[i].detach().requires_grad_(False)
            a_i = a_batch[i].detach()

            def _trans(s):
                return self.transition_mean(s.unsqueeze(0), a_i.unsqueeze(0)).squeeze(0)

            J = torch.autograd.functional.jacobian(_trans, s_i, create_graph=True,
                                                          vectorize=False)
            # J: (S_out, S_in) -- entry (j, i) is ∂s'_j/∂s_i
            # off_graph_mask is (S_src, S_dst) with adj[i, j] semantics
            # so we want |J[j, i]| * off_mask[i, j]; transpose mask to align.
            mask = self.off_graph_mask.T  # now mask[j, i] = off-graph(i->j)
            absJ = J.abs()
            penalty = penalty + (absJ * mask).sum()
            with torch.no_grad():
                abs_off_sum += float((absJ * mask).sum().item())
                n_zeroed += int(((absJ < 1e-3) & (mask > 0)).sum().item())
        penalty = penalty / max(1, n_samples_actual)
        diag = {
            "n_samples": n_samples_actual,
            "n_off_graph_edges": int(n_off),
            "mean_abs_off_graph": abs_off_sum / max(1, n_samples_actual * max(1, n_off)),
            "n_zeroed_total": n_zeroed,
            "frac_zeroed": n_zeroed / max(1, n_samples_actual * max(1, n_off)),
        }
        return penalty, diag


# --------------------------------------------------------------------------- #
# Synthetic SCM-consistent data generator (Phase B training corpus)
# --------------------------------------------------------------------------- #


def _sample_scm_transitions(scm: dict, n: int, action_dim: int = 5,
                              rng: np.random.Generator | None = None
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (s, a, s') triples consistent with the NOTEARS adjacency.

    s ~ N(0, I), then s' = W^T s + noise + action_effect, where W is the
    NOTEARS-weighted adjacency restricted to present edges. Action a is
    a 5-d perturbation added to its target SCM node per ACTION_TO_SCM_VAR.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    W = scm["adjacency_raw"].astype(np.float32)
    V = W.shape[0]
    s = rng.standard_normal((n, V)).astype(np.float32)
    a = rng.standard_normal((n, action_dim)).astype(np.float32) * 0.5
    # Action effect: a[k] adds to s'_{target} with effect-size ~1.0
    sp = s @ W.T  # linear SCM-consistent component
    for k, vname in ACTION_TO_SCM_VAR.items():
        j = scm["var_index"][vname]
        sp[:, j] = sp[:, j] + a[:, k]
    sp = sp + 0.1 * rng.standard_normal(sp.shape).astype(np.float32)
    return s, a, sp


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def run(fast: bool = False) -> dict:
    """Fine-tune the causal world model with SCM Jacobian regularization.

    fast=True  -> 100 fine-tune steps, 1k synthetic train + 256 val samples
    fast=False -> 1000 fine-tune steps, 8k train + 2k val samples
    """
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    scm = load_scm()
    off_mask = adjacency_off_graph_mask(scm)
    state_dim = len(scm["var_names"])
    action_dim = 5

    rng = np.random.default_rng(42)
    n_train = 1000 if fast else 8000
    n_val = 256 if fast else 2000
    n_steps = 100 if fast else 1000

    s_tr, a_tr, sp_tr = _sample_scm_transitions(scm, n_train, action_dim, rng)
    s_va, a_va, sp_va = _sample_scm_transitions(scm, n_val, action_dim, rng)

    device = torch.device("cpu")  # phase B is CPU-only (AECF in bg)
    torch.manual_seed(42)

    model = CausalWorldModel(
        state_dim=state_dim, action_dim=action_dim,
        ensemble_size=5, hidden_dim=64,
        off_graph_mask=off_mask,
    ).to(device)

    s_tr_t = torch.from_numpy(s_tr).to(device)
    a_tr_t = torch.from_numpy(a_tr).to(device)
    sp_tr_t = torch.from_numpy(sp_tr).to(device)
    s_va_t = torch.from_numpy(s_va).to(device)
    a_va_t = torch.from_numpy(a_va).to(device)
    sp_va_t = torch.from_numpy(sp_va).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    reg_w = 0.1  # config: causal.scm_regularization_weight

    # ---- 1. Validation loss BEFORE any training ----
    with torch.no_grad():
        val_before = float(model.ensemble_loss(s_va_t, a_va_t, sp_va_t).item())
    # And measure pre-training off-graph Jacobian fraction zeroed (random init).
    _, pre_diag = model.jacobian_off_graph_penalty(s_va_t[:64], a_va_t[:64], n_samples=32)
    log.info("pre-tune val_loss=%.4f  pre_frac_zeroed=%.3f", val_before, pre_diag["frac_zeroed"])

    # ---- 2. Fine-tune ----
    batch_size = 128
    n = s_tr_t.shape[0]
    for step in range(n_steps):
        idx = torch.randperm(n, device=device)[:batch_size]
        s_b, a_b, sp_b = s_tr_t[idx], a_tr_t[idx], sp_tr_t[idx]
        elbo_loss = model.ensemble_loss(s_b, a_b, sp_b)
        # Sub-sample for the Jacobian penalty (cap to 16 for CPU speed).
        jac_pen, _ = model.jacobian_off_graph_penalty(s_b, a_b, n_samples=16)
        loss = elbo_loss + reg_w * jac_pen
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, n_steps // 5) == 0 or step == n_steps - 1:
            log.info("  step %4d/%d  elbo=%.4f  jac_pen=%.4f",
                          step, n_steps, float(elbo_loss.item()), float(jac_pen.item()))

    # ---- 3. Measure post-training ----
    with torch.no_grad():
        val_after = float(model.ensemble_loss(s_va_t, a_va_t, sp_va_t).item())
    _, post_diag = model.jacobian_off_graph_penalty(s_va_t[:64], a_va_t[:64], n_samples=32)
    log.info("post-tune val_loss=%.4f  post_frac_zeroed=%.3f",
                  val_after, post_diag["frac_zeroed"])

    # ---- 4. Save checkpoint (don't touch Layer 5's best.pt) ----
    ckpt_path = CHECKPOINT_DIR / "causal_world_model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "arch": {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "ensemble_size": 5,
            "hidden_dim": 64,
        },
        "scm_var_names": scm["var_names"],
        "scm_regularization_weight": reg_w,
        "n_steps": n_steps,
    }, ckpt_path)

    results = {
        "n_jacobian_zeroed": int(post_diag["n_zeroed_total"]),
        "n_off_graph_edges": int(post_diag["n_off_graph_edges"]),
        "frac_zeroed": float(post_diag["frac_zeroed"]),
        "frac_zeroed_before": float(pre_diag["frac_zeroed"]),
        "val_loss_before": float(val_before),
        "val_loss_after": float(val_after),
        "val_loss_delta": float(val_after - val_before),
        "n_fine_tune_steps": int(n_steps),
        "scm_regularization_weight": reg_w,
        "duration_s": round(time.time() - t0, 2),
        "checkpoint": str(ckpt_path),
        "fast": bool(fast),
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    log.info("causal_world_model.run -> %s", RESULTS_DIR / "results.json")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = run(fast=True)
    print(json.dumps(out, indent=2))
