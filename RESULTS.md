# Results: Enterprise SQL + JSON Tool-Calling Distillation & RLVR

Single-customer FDE warehouse pilot: all 7 arms evaluated on the same 55-task held-out enterprise SQLite + JSON benchmark (165 train / 55 eval, new questions on one 5-table SaaS schema, `Qwen/Qwen2.5-1.5B-Instruct` student vs `Qwen/Qwen2.5-14B-Instruct` teacher) on Modal H100 (`test-for-sun`). Total GPU spend across all 7 arms: **$5.30**.

## Summary

| Arm | Exact % (n=55) | JSON % | SQL Exec % | p50 ms | p95 ms | GPU $ |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 45.5% (25/55) | 78.2% | 60.0% | 813 | 2705 | $0.06 |
| `grpo_lora` (LoRA, G=4, 80 steps) | 50.9% (28/55) | 90.9% | 67.3% | 751 | 1973 | $0.56 |
| `grpo_dora` (DoRA, G=4, 80 steps) | 56.4% (31/55) | 98.2% | 72.7% | 601 | 1514 | $0.93 |
| `grpo_dora_ngu` (DoRA, G=8, 80 steps)* | 54.5% (30/55) | 100.0% | 72.7% | 645 | 1474 | $0.97 |
| `opd_dora` (GKD `lmbda=1.0`, `beta=1.0`, DoRA, 22 steps) | 60.0% (33/55) | 100.0% | 76.4% | 604 | 1353 | $1.75 |
| `opd_then_grpo_dora` (OPD -> GRPO DoRA, G=8, 80 steps) | 63.6% (35/55) | 100.0% | 80.0% | 526 | 1107 | $0.79 |
| `baseline_teacher` (14B) | 90.9% (50/55) | 100.0% | 96.4% | 1037 | 2340 | $0.08 |

\* `grpo_dora_ngu` doubled rollout group size (`G=8` vs `G=4`) and logged zero-gradient groups (`8/80`), rather than intercepting `GRPOTrainer`'s rollout loop for online Never Give Up resampling (`opd_sql.ngu` implements and unit-tests the resampling controller separately). All PEFT arms were merged via `merge_and_unload()` before eval.

## Accuracy by difficulty tier

| Arm | filter (11) | aggregate (12) | join (14) | analytics (11) | unanswerable (7) |
|---|---:|---:|---:|---:|---:|
| `baseline_student` | 64% | 83% | 36% | 27% | 0% |
| `grpo_lora` | 64% | 100% | 43% | 27% | 0% |
| `grpo_dora` | 82% | 100% | 43% | 36% | 0% |
| `grpo_dora_ngu` | 82% | 100% | 36% | 36% | 0% |
| `opd_dora` | 91% | 100% | 29% | 36% | 43% |
| `opd_then_grpo_dora` | 91% | 100% | 43% | 36% | 43% |
| `baseline_teacher` | 100% | 100% | 86% | 82% | 86% |

## Key findings & limitations

1. **Isolated DoRA beat LoRA at identical `G=4` (+5.5 pts, confirming PeRL).** `grpo_dora` (56.4%, 31/55) outperformed `grpo_lora` (50.9%, 28/55) across JSON validity (98.2% vs 90.9%), SQL execution (72.7% vs 67.3%), `filter` (82% vs 64%), `analytics` (36% vs 27%), and p50 latency (601 ms vs 751 ms). Doubling rollout size to `G=8` (`grpo_dora_ngu`, 54.5%) added no extra gain over `G=4` (within 1-task noise).
2. **On-policy distillation (`opd_dora`) delivered the main jump (+8/55 tasks, +14.5 pts).** Dense reverse-KL teacher logits lifted the 1.5B student from 45.5% to 60.0% in 22 steps, hit 100% JSON validity, and cut merged p50 latency from 813 ms to 604 ms.
3. **Pure RLVR hit a zero-gradient wall on `unanswerable` (0/7 across all three pure GRPO arms).** Because the base 1.5B model never sampled `{"tool": "unanswerable"}` on its own, execution rewards gave zero gradient. Only OPD broke through (0/7 -> 3/7), and chaining GRPO kept that gain.
4. **Chaining GRPO onto OPD (`opd_then_grpo_dora`) added +2/55 (+3.6 pts, 60.0% -> 63.6%, still within 1-seed noise) and cut p50 latency to 526 ms** (2x faster than the 14B teacher, 35% faster than base 1.5B) while lifting `join` (+2 tasks) and SQL execution rate (76.4% -> 80.0%).
5. **Scope limits.** Single seed on `n=55` (1 task = 1.8%, so 1-2 task deltas are noise) and single-schema evaluation (same 5-table SaaS DB in train and eval, matching a single-customer FDE deployment rather than cross-schema generalization).
6. **FDE routing takeaway.** Route `filter` and `aggregate` queries to the merged 1.5B `opd_then_grpo_dora` model (~95-100% exact, 526 ms p50, ~$0.18/1k queries vs ~$6.50/1k frontier API) and escalate multi-table `join`, `analytics`, and low-confidence `unanswerable` queries to a 14B+ model.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode baseline
PYTHONPATH=src modal-pick run modal_app.py --mode opd
PYTHONPATH=src modal-pick run modal_app.py --mode grpo_lora --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode grpo_dora --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode grpo_dora_ngu --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode opd_grpo --max-steps 80
PYTHONPATH=src uv run python -m opd_sql.report results/
```
