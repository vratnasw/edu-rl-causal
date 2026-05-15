"""Smoke test: imports all module stubs and verifies they raise
NotImplementedError at run() time. Phase A scaffold guarantee."""
from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable without an installed package
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def test_imports_and_not_implemented():
    import pytest
    from src.models import causal_world_model as _models_causal_world_model
    from src.models import interventional_bellman as _models_interventional_bellman
    from src.models import causal_sac as _models_causal_sac
    from src.analysis import confounding_analysis as _analysis_confounding_analysis
    from src.analysis import do_calculus_validation as _analysis_do_calculus_validation
    mods = [_models_causal_world_model, _models_interventional_bellman, _models_causal_sac, _analysis_confounding_analysis, _analysis_do_calculus_validation]
    assert len(mods) > 0, "no modules collected"
    for m in mods:
        with pytest.raises(NotImplementedError):
            m.run()


def test_config_loads():
    sys.path.insert(0, str(REPO / "src"))
    from utils.config_loader import load_config
    cfg = load_config()
    assert isinstance(cfg, dict)
    assert "data" in cfg
