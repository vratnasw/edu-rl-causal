"""Bellman target under do-calculus with backdoor adjustment.

Wraps a `CausalWorldModel` (or any (s, a) -> s' module) and exposes
`predict_do(s, a)` that returns E[s'|do(a)] via the SCM backdoor adjustment:

    P(s' | do(a)) = Σ_z P(s' | s, a, z) · P(z)

where Z = backdoor adjustment set for the action's target SCM variable.
Computed by Monte-Carlo over `n_mc` independent draws of the back-door
variables Z, holding (s, a) fixed and re-injecting Z into the state vector
that is fed to the world model.

Backdoor sets are pre-computed per (action_idx, outcome_var) by
utils.scm_loader.backdoor_set, then unioned across the 5 anchored outcomes
to produce a single Z set per action — this is the conservative choice
(adjust for the maximal set required by any outcome we evaluate).

This is invoked from causal_sac.py to build TD targets that respect the
SCM DAG instead of the observational distribution.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from utils.scm_loader import (
    ACTION_TO_SCM_VAR,
    OUTCOME_VARS,
    backdoor_set,
    load_scm,
)

log = logging.getLogger(__name__)


class InterventionalBellman:
    """Do-calculus wrapper around a world-model transition.

    The world model is expected to expose `transition_mean(s, a) -> s'` and
    optionally `predict(s, a) -> (mean, epi, ale)`. We add `predict_do` that
    returns the backdoor-adjusted E[s'|do(a)].
    """

    def __init__(self, world_model, scm: Optional[dict] = None,
                  n_mc: int = 4, device: Optional[torch.device] = None):
        self.wm = world_model
        self.scm = scm if scm is not None else load_scm()
        self.n_mc = int(n_mc)
        self.device = device or torch.device("cpu")
        self.var_index = self.scm["var_index"]
        self.adjacency = self.scm["adjacency"]
        self._backdoor_cache: dict[int, list[int]] = {}
        self._precompute_backdoor_sets()

    # ------------------------------------------------------------------ #
    # Backdoor caching
    # ------------------------------------------------------------------ #

    def _precompute_backdoor_sets(self) -> None:
        """For each action index, take the union of backdoor sets across
        all anchored outcomes. This is the variable set we'll marginalize
        over when computing P(s'|do(a))."""
        adj = self.adjacency
        vi = self.var_index
        for a_idx, scm_var in ACTION_TO_SCM_VAR.items():
            a_node = vi.get(scm_var)
            if a_node is None:
                self._backdoor_cache[a_idx] = []
                continue
            z_union: set[int] = set()
            for ovar in OUTCOME_VARS:
                y_node = vi.get(ovar)
                if y_node is None:
                    continue
                z_union.update(backdoor_set(adj, a_node, y_node))
            self._backdoor_cache[a_idx] = sorted(z_union)
        log.info(
            "backdoor sets per action: %s",
            {a: [self.scm["var_names"][i] for i in z]
              for a, z in self._backdoor_cache.items()},
        )

    def backdoor_set(self, action_idx: int) -> list[int]:
        return list(self._backdoor_cache.get(action_idx, []))

    # ------------------------------------------------------------------ #
    # Do-calculus prediction
    # ------------------------------------------------------------------ #

    def predict_do(self, state: torch.Tensor, action: torch.Tensor,
                    action_idx: int | None = None) -> torch.Tensor:
        """Return E[s'|do(a)] for a batch of (s, a) by Monte-Carlo over Z.

        If `action_idx` is None we marginalize over ALL action-component
        backdoor sets (union) — this is the conservative target used for
        the SAC critic.
        """
        if action_idx is None:
            # union over all action components
            z_set: set[int] = set()
            for a in self._backdoor_cache.values():
                z_set.update(a)
            z_idx = sorted(z_set)
        else:
            z_idx = self._backdoor_cache.get(action_idx, [])

        if not z_idx:
            # No backdoor variables -> observational == interventional
            return self.wm.transition_mean(state, action)

        B = state.shape[0]
        device = state.device
        accum = state.new_zeros((B, state.shape[1]))
        z_tensor_idx = torch.as_tensor(z_idx, dtype=torch.long, device=device)
        for _ in range(self.n_mc):
            # Draw Z ~ N(0, 1) marginal — the simulated SCM uses standardized
            # variables so this matches P(Z) by construction.
            s_intervened = state.clone()
            z_draw = torch.randn(B, len(z_idx), device=device)
            s_intervened.index_copy_(
                1, z_tensor_idx,
                z_draw,
            )
            mu = self.wm.transition_mean(s_intervened, action)
            accum = accum + mu
        return accum / float(self.n_mc)

    # ------------------------------------------------------------------ #
    # Critic target helper
    # ------------------------------------------------------------------ #

    def interventional_q_target(self, state: torch.Tensor, action: torch.Tensor,
                                  reward: torch.Tensor, done: torch.Tensor,
                                  next_action_sampler,
                                  target_critic,
                                  gamma: float,
                                  alpha: torch.Tensor) -> torch.Tensor:
        """Compute y = r + γ (1-d) [min(Q1', Q2')(s'_do, a') - α log π(a'|s'_do)]
        where s'_do = E[s'|do(a)] via backdoor adjustment."""
        with torch.no_grad():
            sp_do = self.predict_do(state, action, action_idx=None)
            a_next, lp_next = next_action_sampler(sp_do)
            tq1, tq2 = target_critic(sp_do, a_next)
            target_q = torch.min(tq1, tq2) - alpha * lp_next
            y = reward + (1.0 - done) * gamma * target_q
        return y


def run(fast: bool = False) -> dict:
    """Smoke entry-point: load SCM, build a tiny WM, exercise the wrapper.

    The actual interventional Bellman is exercised from causal_sac.py.
    This `run` returns a dict so the orchestrator + tests can call it.
    """
    import json
    import time
    from pathlib import Path

    from models.causal_world_model import CausalWorldModel
    from utils.scm_loader import adjacency_off_graph_mask

    t0 = time.time()
    scm = load_scm()
    off_mask = adjacency_off_graph_mask(scm)
    wm = CausalWorldModel(state_dim=len(scm["var_names"]), action_dim=5,
                                ensemble_size=2, hidden_dim=32,
                                off_graph_mask=off_mask)
    wm.eval()
    bell = InterventionalBellman(wm, scm=scm, n_mc=2 if fast else 4)

    # exercise predict_do
    s = torch.randn(8, len(scm["var_names"]))
    a = torch.randn(8, 5) * 0.1
    with torch.no_grad():
        s_obs = wm.transition_mean(s, a)
        s_do = bell.predict_do(s, a, action_idx=None)
    diff = float((s_do - s_obs).abs().mean().item())

    out_dir = Path(__file__).resolve().parents[2] / "results" / "interventional_bellman"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "backdoor_sets": {
            int(a_idx): [scm["var_names"][i] for i in z]
            for a_idx, z in bell._backdoor_cache.items()
        },
        "n_actions_with_backdoor": int(sum(1 for z in bell._backdoor_cache.values() if z)),
        "mean_abs_do_minus_obs": diff,
        "n_mc": int(bell.n_mc),
        "duration_s": round(time.time() - t0, 2),
        "fast": bool(fast),
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import json
    import logging as _l
    _l.basicConfig(level=_l.INFO)
    print(json.dumps(run(fast=True), indent=2))
