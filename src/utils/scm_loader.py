"""SCM loading helpers.

Loads the Layer 2 NOTEARS adjacency (14x14 over interpretable CA-district
variables) plus the variable name vector, builds the action->SCM-variable
proxy mapping, and pre-computes backdoor adjustment sets per (action_var,
outcome_var) pair via a DAG ancestor walk.

The SCM is treated as the "structural skeleton" the causal world model is
fine-tuned to respect, and as the source of truth for do-calculus
adjustment in the interventional Bellman target.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ADJ = REPO.parent / "edu-causal-rl" / "results" / "scm" / "adjacency.npy"
DEFAULT_EDGE_CONF = REPO.parent / "edu-causal-rl" / "results" / "scm" / "edge_confidence.json"
DEFAULT_SUMMARY = REPO.parent / "edu-causal-rl" / "results" / "scm" / "summary.json"

# Mapping from Layer-5 action proxies (5 actions) to SCM variable names.
# Each row maps an action index to the SCM variable it most directly
# perturbs; backdoor sets are then computed relative to the action's
# target SCM variable.
ACTION_TO_SCM_VAR: dict[int, str] = {
    0: "lcff_treated",         # a_ppu_expenditure -> LCFF intensity proxy
    1: "teachers_experienced", # a_teacher_student_ratio
    2: "english_learners_pct", # a_ell_program_intensity
    3: "upp_pct",              # a_intervention_budget_pct
    4: "enrollment_total",     # a_infra_spend_pct (capacity)
}

ACTION_NAMES = [
    "ppu_expenditure",
    "teacher_student_ratio",
    "ell_program_intensity",
    "intervention_budget_pct",
    "infra_spend_pct",
]

# Outcome variables the do-calculus validator anchors against.
OUTCOME_VARS = [
    "caaspp_math_met_pct",
    "caaspp_ela_met_pct",
    "chronic_absenteeism_rate",
    "graduation_count",
    "dropout_count",
]


def load_scm(adjacency_path: str | Path | None = None,
             edge_confidence_path: str | Path | None = None,
             summary_path: str | Path | None = None) -> dict:
    """Load adjacency matrix, variable names, and edge metadata.

    Returns dict with keys:
      adjacency:   (V, V) float numpy array. adj[i,j]=1 iff i->j present.
      var_names:   list[str] of length V (row/col order)
      edges:       list of edge dicts (src, dst, weight, bootstrap_confidence)
      n_variables, n_observations, n_edges (from summary)
    """
    adj_p = Path(adjacency_path) if adjacency_path else DEFAULT_ADJ
    if not adj_p.exists():
        raise FileNotFoundError(f"SCM adjacency not found at {adj_p}")
    adj = np.load(adj_p)
    # Binarize defensively (NOTEARS stores weights; we want presence)
    adj_bin = (np.abs(adj) > 1e-9).astype(np.int8)

    ec_p = Path(edge_confidence_path) if edge_confidence_path else DEFAULT_EDGE_CONF
    edge_meta = json.loads(ec_p.read_text(encoding="utf-8"))
    var_names = list(edge_meta.get("variables", []))
    edges = list(edge_meta.get("edges", []))

    if len(var_names) != adj_bin.shape[0]:
        raise ValueError(
            f"adjacency shape {adj_bin.shape} inconsistent with "
            f"{len(var_names)} variable names"
        )

    sum_p = Path(summary_path) if summary_path else DEFAULT_SUMMARY
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}

    return {
        "adjacency": adj_bin,
        "adjacency_raw": adj,
        "var_names": var_names,
        "var_index": {v: i for i, v in enumerate(var_names)},
        "edges": edges,
        "n_variables": int(summary.get("n_variables", adj_bin.shape[0])),
        "n_observations": int(summary.get("n_observations", 0)),
        "n_edges": int(summary.get("n_edges", int(adj_bin.sum()))),
    }


def parents_of(adj: np.ndarray, j: int) -> list[int]:
    """Return list of i such that adj[i, j] == 1."""
    return [i for i in range(adj.shape[0]) if adj[i, j] != 0]


def ancestors_of(adj: np.ndarray, j: int) -> set[int]:
    """All ancestors of node j (transitive closure of parents)."""
    out: set[int] = set()
    frontier = [j]
    while frontier:
        cur = frontier.pop()
        for p in parents_of(adj, cur):
            if p not in out and p != j:
                out.add(p)
                frontier.append(p)
    return out


def backdoor_set(adj: np.ndarray, a: int, y: int) -> list[int]:
    """Backdoor adjustment set Z for do(a) -> y.

    Implements a simplified backdoor criterion: Z = parents(a) ∩ ancestors(y),
    excluding a, y, and descendants of a (no descendants of a can be in Z
    by the backdoor criterion). For the layered NOTEARS DAG produced by
    Layer 2 this matches the standard adjustment formula
    P(y|do(a)) = Σ_z P(y|a,z) P(z).
    """
    pa = set(parents_of(adj, a))
    anc_y = ancestors_of(adj, y)
    # Descendants of a should be excluded (forward closure).
    desc_a: set[int] = set()
    frontier = [a]
    while frontier:
        cur = frontier.pop()
        for k in range(adj.shape[0]):
            if adj[cur, k] != 0 and k not in desc_a and k != a:
                desc_a.add(k)
                frontier.append(k)
    z = sorted((pa & anc_y) - {a, y} - desc_a)
    return z


def backdoor_sets_for_actions(scm: dict) -> dict:
    """Pre-compute backdoor sets for each (action, outcome) pair.

    Returns dict keyed by (action_idx, outcome_var) -> list[var_idx].
    """
    adj = scm["adjacency"]
    vi = scm["var_index"]
    out: dict[tuple[int, str], list[int]] = {}
    for a_idx, scm_var in ACTION_TO_SCM_VAR.items():
        a_node = vi.get(scm_var)
        if a_node is None:
            continue
        for ovar in OUTCOME_VARS:
            y_node = vi.get(ovar)
            if y_node is None:
                continue
            out[(a_idx, ovar)] = backdoor_set(adj, a_node, y_node)
    return out


def adjacency_off_graph_mask(scm: dict) -> np.ndarray:
    """Boolean (V, V) mask where adj[i,j]==0 (no causal edge i->j)."""
    a = scm["adjacency"]
    return (a == 0).astype(bool)


def load_anchor_effects(path: str | Path | None = None) -> dict:
    """Load Layer 2 anchor effects (RD-anchored ATEs) for outcomes.

    Returns dict {outcome_name -> {"anchor": float, "ate_se": float}}.
    Falls back to results/interventional/summary.json (canonical anchor location)
    when the standalone anchor_effects.json contains null rows (the known
    Layer-2 partial-null bug).
    """
    if path is None:
        path = REPO.parent / "edu-causal-rl" / "results" / "interventional" / "summary.json"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"anchor file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    anchors: dict[str, dict] = {}
    for ovar, payload in (raw.get("outcomes") or {}).items():
        if not isinstance(payload, dict):
            continue
        a = payload.get("anchor")
        se = payload.get("ate_se")
        if a is None or se is None:
            continue
        anchors[ovar] = {"anchor": float(a), "ate_se": float(se),
                          "ate": float(payload.get("ate", a))}
    return anchors
