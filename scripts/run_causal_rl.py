"""Phase-B orchestrator for edu-rl-causal.

Steps:
  1. Fine-tune SCM-regularized world model (causal_world_model.run)
  2. Smoke-test the interventional Bellman wrapper
  3. Train the causal SAC on top of it
  4. Run confounding-sensitivity analysis (causal vs observational SAC)
  5. Run do-calculus validation against Layer 2 anchors
  6. Aggregate paper-summary metrics into results/causal_paper_summary.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

logging.basicConfig(level=logging.INFO,
                      format="%(asctime)s %(levelname)s :: %(message)s",
                      datefmt="%H:%M:%S")
log = logging.getLogger("run_causal_rl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true",
                       help="100 WM steps, 1000 SAC steps, smaller batches")
    ap.add_argument("--full", action="store_true",
                       help="1000 WM steps, 5000 SAC steps, full batches")
    ap.add_argument("--skip-confounding", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()

    fast = args.fast or not args.full
    t_total = time.time()
    log.info("=== Phase B orchestrator (fast=%s) ===", fast)

    # 1. Causal world model
    log.info("--- step 1/5: causal_world_model ---")
    from models.causal_world_model import run as run_wm
    wm_res = run_wm(fast=fast)
    log.info("  WM: frac_zeroed=%.3f, val_loss_delta=%+.3f, dur=%.1fs",
                  wm_res["frac_zeroed"], wm_res["val_loss_delta"], wm_res["duration_s"])

    # 2. Interventional Bellman smoke
    log.info("--- step 2/5: interventional_bellman smoke ---")
    from models.interventional_bellman import run as run_ib
    ib_res = run_ib(fast=fast)
    log.info("  IB: %d actions with non-empty backdoor sets, |Δ(do-obs)|=%.4f",
                  ib_res["n_actions_with_backdoor"], ib_res["mean_abs_do_minus_obs"])

    # 3. Causal SAC
    log.info("--- step 3/5: causal_sac ---")
    from models.causal_sac import run as run_sac
    sac_res = run_sac(fast=fast)
    log.info("  SAC: final loss_q=%.3f, q_mean=%.3f, dur=%.1fs",
                  sac_res["final_loss_q"], sac_res["final_q_mean"], sac_res["duration_s"])

    # 4. Confounding analysis
    cf_res = None
    if not args.skip_confounding:
        log.info("--- step 4/5: confounding_analysis ---")
        from analysis.confounding_analysis import run as run_cf
        cf_res = run_cf(fast=fast)
        log.info("  Confounding: total_mean=%.4f, per-lever=%s",
                      cf_res["total_mean"],
                      ["%.3f" % x for x in cf_res["per_lever_mean_abs"]])

    # 5. Do-calculus validation
    dv_res = None
    if not args.skip_validation:
        log.info("--- step 5/5: do_calculus_validation ---")
        from analysis.do_calculus_validation import run as run_dv
        dv_res = run_dv(fast=fast)
        log.info("  Validation: consistency=%.2f (%d/%d anchors)",
                      dv_res["consistency_score"], dv_res["n_consistent"],
                      dv_res["n_anchors_checked"])

    # 6. Paper summary
    summary = {
        "scm_regularization": {
            "frac_jacobian_zeroed": float(wm_res["frac_zeroed"]),
            "frac_jacobian_zeroed_before": float(wm_res.get("frac_zeroed_before", 0.0)),
            "n_jacobian_zeroed": int(wm_res["n_jacobian_zeroed"]),
            "n_off_graph_edges": int(wm_res["n_off_graph_edges"]),
            "val_loss_delta": float(wm_res["val_loss_delta"]),
        },
        "confounding_bias": {
            "per_lever_mean_abs": (cf_res["per_lever_mean_abs"] if cf_res else None),
            "per_lever_names": (cf_res["per_lever_names"] if cf_res else None),
            "total_mean": (float(cf_res["total_mean"]) if cf_res else None),
        },
        "do_calculus_validation": {
            "consistency_score": (float(dv_res["consistency_score"]) if dv_res else None),
            "n_anchors_checked": (int(dv_res["n_anchors_checked"]) if dv_res else None),
        },
        "fast": bool(fast),
        "total_duration_s": round(time.time() - t_total, 2),
    }
    out_path = REPO / "results" / "causal_paper_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    log.info("=== DONE in %.1fs ===", time.time() - t_total)
    log.info("paper summary -> %s", out_path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
