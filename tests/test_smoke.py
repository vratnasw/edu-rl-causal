"""Phase B smoke tests: imports + SCM adjacency consistency + Jacobian
computation + confounding-bias value-type sanity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Make src/ importable without an installed package
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))


def test_scm_loader_shape_and_var_alignment():
    from utils.scm_loader import load_scm, adjacency_off_graph_mask
    scm = load_scm()
    assert isinstance(scm["adjacency"], np.ndarray)
    V = len(scm["var_names"])
    assert scm["adjacency"].shape == (V, V)
    # 14 variables per the canonical Layer-2 SCM
    assert V == 14
    off = adjacency_off_graph_mask(scm)
    assert off.shape == (V, V)
    # Most entries should be off-graph (sparse DAG)
    assert off.sum() > V * V * 0.5


def test_jacobian_computation_returns_finite():
    from utils.scm_loader import load_scm, adjacency_off_graph_mask
    from models.causal_world_model import CausalWorldModel
    scm = load_scm()
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=2, hidden_dim=32,
        off_graph_mask=adjacency_off_graph_mask(scm),
    )
    s = torch.randn(8, len(scm["var_names"]))
    a = torch.randn(8, 5) * 0.1
    pen, diag = wm.jacobian_off_graph_penalty(s, a, n_samples=4)
    assert torch.isfinite(pen).all(), f"penalty not finite: {pen}"
    assert float(pen.item()) >= 0.0
    assert diag["n_off_graph_edges"] > 0
    assert 0.0 <= diag["frac_zeroed"] <= 1.0


def test_backdoor_sets_present_for_at_least_one_action():
    from utils.scm_loader import load_scm, backdoor_sets_for_actions
    scm = load_scm()
    bd = backdoor_sets_for_actions(scm)
    assert len(bd) > 0
    # at least one (action, outcome) pair has a non-empty backdoor set
    assert any(len(z) > 0 for z in bd.values())


def test_interventional_bellman_predict_do_runs():
    from utils.scm_loader import load_scm, adjacency_off_graph_mask
    from models.causal_world_model import CausalWorldModel
    from models.interventional_bellman import InterventionalBellman
    scm = load_scm()
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=2, hidden_dim=32,
        off_graph_mask=adjacency_off_graph_mask(scm),
    )
    bell = InterventionalBellman(wm, scm=scm, n_mc=2)
    s = torch.randn(4, len(scm["var_names"]))
    a = torch.randn(4, 5) * 0.1
    sp = bell.predict_do(s, a, action_idx=None)
    assert sp.shape == s.shape
    assert torch.isfinite(sp).all()


def test_confounding_bias_values_are_floats():
    """Smoke: build two short agents and verify per-lever bias is numeric."""
    from utils.scm_loader import load_scm, adjacency_off_graph_mask
    from models.causal_world_model import CausalWorldModel
    from models.causal_sac import _train_one_agent
    scm = load_scm()
    wm = CausalWorldModel(
        state_dim=len(scm["var_names"]), action_dim=5,
        ensemble_size=2, hidden_dim=32,
        off_graph_mask=adjacency_off_graph_mask(scm),
    )
    causal_agent, _ = _train_one_agent(wm, scm, mode="causal", n_steps=10, batch_size=16, seed=1)
    obs_agent, _ = _train_one_agent(wm, scm, mode="observational", n_steps=10, batch_size=16, seed=1)
    s = torch.randn(16, len(scm["var_names"]))
    with torch.no_grad():
        a_c = causal_agent.recommend(s).cpu().numpy()
        a_o = obs_agent.recommend(s).cpu().numpy()
    per_lever = np.abs(a_c - a_o).mean(axis=0)
    assert per_lever.shape == (5,)
    for v in per_lever:
        assert isinstance(float(v), float)
        assert np.isfinite(v)


def test_config_loads():
    from utils.config_loader import load_config
    cfg = load_config()
    assert isinstance(cfg, dict)
    assert "data" in cfg
