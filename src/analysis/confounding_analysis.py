"""Confounding-sensitivity sweep.

Trains a "causal" and an "observational" SAC under identical conditions
(same WM, same synthetic SCM-consistent transitions, same seed for the
data generator) and compares the recommended actions across a held-out
set of districts.

The only difference between the two agents is the TD-target's next state:
the causal agent uses E[s'|do(a)] via backdoor adjustment, the
observational agent uses E[s'|s,a] (no adjustment). Any divergence in
policy is therefore attributable to confounding.

Outputs:
  - figures/confounding_bias_by_lever.pdf  (5 bars, one per action lever)
  - results/analysis/confounding_analysis.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Path-injected imports so we can run as a module from scripts/
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from models.causal_sac import CausalSAC, _train_one_agent  # noqa: E402
from models.causal_world_model import (  # noqa: E402
    CausalWorldModel,
    _sample_scm_transitions,
)
from utils.scm_loader import (  # noqa: E402
    ACTION_NAMES,
    adjacency_off_graph_mask,
    load_scm,
)

log = logging.getLogger(__name__)


def run(fast: bool = False) -> dict:
    t0 = time.time()
    RESULTS_DIR = REPO / "results" / "analysis"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = REPO / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR = REPO / "results" / "checkpoints"

    scm = load_scm()
    off_mask = adjacency_off_graph_mask(scm)

    # Build shared world model (load fine-tuned ckpt if available)
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=5, hidden_dim=64, off_graph_mask=off_mask,
    )
    wm_ckpt = CKPT_DIR / "causal_world_model.pt"
    if wm_ckpt.exists():
        sd = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
        wm.load_state_dict(sd["state_dict"])
        log.info("loaded causal_world_model from %s", wm_ckpt)

    n_steps = 800 if fast else 4000

    log.info("training causal agent...")
    causal_agent, _ = _train_one_agent(wm, scm, mode="causal", n_steps=n_steps,
                                            batch_size=64, seed=42)
    log.info("training observational agent...")
    obs_agent, _ = _train_one_agent(wm, scm, mode="observational", n_steps=n_steps,
                                            batch_size=64, seed=42)

    # ---- evaluate on a "held-out districts" sample ----
    rng = np.random.default_rng(99)
    n_eval = 256 if fast else 1000
    s_eval, _, _ = _sample_scm_transitions(scm, n_eval, action_dim=5, rng=rng)
    s_eval_t = torch.from_numpy(s_eval)
    with torch.no_grad():
        a_causal = causal_agent.recommend(s_eval_t).cpu().numpy()
        a_obs = obs_agent.recommend(s_eval_t).cpu().numpy()
    diff = np.abs(a_causal - a_obs)  # (n_eval, 5)
    per_lever_mean = diff.mean(axis=0).tolist()
    total_mean = float(diff.mean())

    # Top-5 districts most affected (rows with largest L2 ‖Δa‖)
    row_l2 = np.linalg.norm(diff, axis=1)
    worst_idx = np.argsort(-row_l2)[:5].tolist()

    # ---- figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(ACTION_NAMES, per_lever_mean, color="#3b6e8f")
        ax.set_ylabel(r"$\mathbb{E}_{\mathrm{districts}}\, |a_{\mathrm{causal}} - a_{\mathrm{obs}}|$")
        ax.set_title("Confounding bias per policy lever\n(causal SAC vs observational SAC)")
        ax.set_xticklabels(ACTION_NAMES, rotation=20, ha="right")
        plt.tight_layout()
        fig_path = FIG_DIR / "confounding_bias_by_lever.pdf"
        fig.savefig(fig_path)
        plt.close(fig)
        fig_msg = str(fig_path)
    except Exception as e:
        log.warning("matplotlib figure write failed: %s", e)
        fig_msg = f"FAILED: {e}"

    causal_agent.save(CKPT_DIR / "causal_sac_eval.pt")
    obs_agent.save(CKPT_DIR / "observational_sac_eval.pt")

    out = {
        "per_lever_mean_abs": [float(x) for x in per_lever_mean],
        "per_lever_names": list(ACTION_NAMES),
        "total_mean": float(total_mean),
        "n_eval_districts": int(n_eval),
        "districts_most_affected": [int(i) for i in worst_idx],
        "districts_most_affected_l2": [float(row_l2[i]) for i in worst_idx],
        "figure": fig_msg,
        "duration_s": round(time.time() - t0, 2),
        "fast": bool(fast),
    }
    (RESULTS_DIR / "confounding_analysis.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(fast=True), indent=2))
