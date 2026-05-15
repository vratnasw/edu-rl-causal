# edu-rl-causal

**Status:** SCAFFOLD (Phase A). Module files raise `NotImplementedError`.
Phase B implementation pending.

**Target journal:** Annals of Statistics or NeurIPS Causal track

## Research question

Do policies trained on a world model that respects the Layer-2 structural causal model (with backdoor adjustment) generalize to held-out districts better than confounded model-free baselines?

## Description

Causal RL -- Layer-2 SCM-constrained world model + do-calculus interventional Bellman.

## Architecture overview

World model regularized toward the SCM adjacency from Layer 2; Bellman target uses do-calculus expectations under backdoor adjustment; SAC actor-critic on top of the causal world model.

## Layout

```
config/                # config.yaml + canonical r2_client.py
src/                   # module stubs (raise NotImplementedError)
scripts/preflight.py   # infra check (R2 + checkpoints + GPU)
scripts/run_*.py       # orchestrator stub
tests/test_smoke.py    # imports + NotImplementedError assertions
notebooks/             # exploration stub
figures/, results/     # output dirs
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in R2 credentials
python scripts/preflight.py
python scripts/run_*.py --fast
pytest tests/
```

## Phase B will produce

- Causal world-model checkpoint
- do-calculus validation table
- Confounding-sensitivity sweep

## Operational note

The AECF national pull is running in background on this dev machine; do
not attempt parallel heavy compute (training, large embedding jobs) that
might conflict with it.
