"""Validation of do-calculus assumptions against Layer 2 anchors.

For each anchored outcome (Layer 2 RD-anchored ATE), we simulate the
LCFF concentration-grant intervention -- treating it as
do(lcff_treated += 1.0) under the SCM-aligned world model -- and compare
the predicted outcome change Δy to the anchor ± 2·SE. The consistency
score is the fraction of anchors that land within the band.

Outputs: results/analysis/do_calculus_validation.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from models.causal_world_model import (  # noqa: E402
    CausalWorldModel,
    _sample_scm_transitions,
)
from models.interventional_bellman import InterventionalBellman  # noqa: E402
from utils.scm_loader import (  # noqa: E402
    ACTION_TO_SCM_VAR,
    adjacency_off_graph_mask,
    load_anchor_effects,
    load_scm,
)

log = logging.getLogger(__name__)


def _delta_outcome_under_intervention(wm: CausalWorldModel,
                                          bell: InterventionalBellman,
                                          scm: dict, outcome_var: str,
                                          n_districts: int = 1000,
                                          seed: int = 7) -> tuple[float, float]:
    """Returns (mean Δy_do, sd Δy_do) where Δy = E[y|do(lcff=+1)] - E[y|do(lcff=0)].

    The "districts" are sampled SCM-consistent states; the intervention is
    a unit increase on a_ppu_expenditure (action index 0), whose target
    SCM variable is `lcff_treated`.
    """
    rng = np.random.default_rng(seed)
    s, a0, _ = _sample_scm_transitions(scm, n_districts, action_dim=5, rng=rng)
    s_t = torch.from_numpy(s)
    a_base = torch.zeros(n_districts, 5)
    a_int = torch.zeros(n_districts, 5)
    a_int[:, 0] = 1.0  # do(lcff_treated += 1.0) via the action proxy

    vi = scm["var_index"]
    y_j = vi.get(outcome_var)
    if y_j is None:
        return float("nan"), float("nan")
    with torch.no_grad():
        sp_base = bell.predict_do(s_t, a_base, action_idx=0)
        sp_int = bell.predict_do(s_t, a_int, action_idx=0)
        dy = (sp_int[:, y_j] - sp_base[:, y_j]).cpu().numpy()
    return float(dy.mean()), float(dy.std(ddof=1))


def run(fast: bool = False) -> dict:
    t0 = time.time()
    out_dir = REPO / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT_DIR = REPO / "results" / "checkpoints"

    scm = load_scm()
    off_mask = adjacency_off_graph_mask(scm)
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=5, hidden_dim=64, off_graph_mask=off_mask,
    )
    ckpt = CKPT_DIR / "causal_world_model.pt"
    if ckpt.exists():
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        wm.load_state_dict(sd["state_dict"])
        log.info("loaded causal_world_model from %s", ckpt)
    else:
        log.warning("no fine-tuned WM; using fresh init -- consistency will be low")
    wm.eval()

    bell = InterventionalBellman(wm, scm=scm, n_mc=4)

    anchors = load_anchor_effects()
    n_districts = 256 if fast else 1000

    per_anchor = []
    n_consistent = 0
    n_checked = 0
    for outcome_var, payload in anchors.items():
        anchor = payload["anchor"]
        se = payload["ate_se"]
        # Skip outcomes not in the SCM variable space
        if outcome_var not in scm["var_index"]:
            log.info("skip %s: not in SCM vars", outcome_var)
            continue
        mean_dy, sd_dy = _delta_outcome_under_intervention(
            wm, bell, scm, outcome_var, n_districts=n_districts, seed=7
        )
        within = abs(mean_dy - anchor) <= 2.0 * se
        n_checked += 1
        if within:
            n_consistent += 1
        per_anchor.append({
            "outcome": outcome_var,
            "anchor": float(anchor),
            "anchor_se": float(se),
            "predicted_delta": float(mean_dy),
            "predicted_sd": float(sd_dy),
            "within_2_se": bool(within),
            "z_score": float((mean_dy - anchor) / max(se, 1e-9)),
        })
        log.info("%s: anchor=%+.4f±%.4f, pred=%+.4f -> within2se=%s",
                  outcome_var, anchor, se, mean_dy, within)

    score = n_consistent / max(1, n_checked)
    out = {
        "consistency_score": float(score),
        "n_anchors_checked": int(n_checked),
        "n_consistent": int(n_consistent),
        "per_anchor": per_anchor,
        "intervention": "do(lcff_treated += 1.0) via a_ppu_expenditure",
        "duration_s": round(time.time() - t0, 2),
        "fast": bool(fast),
    }
    (out_dir / "do_calculus_validation.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(fast=True), indent=2))
