# opd-sql-distill

> Historical scores use a row split that shared query templates across training and evaluation. The current split holds out SQL families, compares numeric values without rounding and counts SQL execution only on answerable tasks. Retrain and rerun all arms before comparing scores.

Can a distilled 1.5B-1.7B model replace a 14B teacher or frontier API on enterprise SQL + JSON tool-calling?

Built from Obsidian vault research notes:
- On-policy distillation (OPD / reverse KL via TRL `GKDTrainer`, `lmbda=1.0`, `beta=1.0`)
- PeRL finding: DoRA (`use_dora=True`) vs standard LoRA for RLVR
- Never Give Up (NGU): resample all-wrong GRPO groups with probability `P=0.9` to recover non-zero gradient batches

## Arms

1. `baseline`: Student zero-shot vs Teacher (accuracy, latency, $/1k queries)
2. `opd`: On-policy distillation (Teacher -> Student, DoRA, reverse KL)
3. `grpo_lora`: Verifiable-reward GRPO with standard LoRA
4. `grpo_dora_ngu`: Verifiable-reward GRPO with DoRA + Never Give Up resampling

## Quickstart

```bash
# 1. Local unit tests (DB, dataset, verifier, NGU sampler)
uv run --extra dev pytest -v

# 2. Modal smoke test (L4, ~2 min, ~$0.05)
modal run modal_app.py --mode smoke

# 3. Baseline student + teacher eval (H100)
modal run modal_app.py --mode baseline

# 4. Run OPD or GRPO arms (H100)
modal run modal_app.py --mode opd
modal run modal_app.py --mode grpo_lora
modal run modal_app.py --mode grpo_dora_ngu

# 5. Print FDE comparison report
uv run python -m opd_sql.report results/family_v2/
```
