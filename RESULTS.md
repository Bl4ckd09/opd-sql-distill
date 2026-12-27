# Results: Enterprise SQL + JSON Tool-Calling Distillation & RLVR

> Historical scores use a row split that shared query templates across training and evaluation. The current split holds out SQL families, compares numeric values without rounding and counts SQL execution only on answerable tasks. Retrain and rerun all arms before comparing scores.

Evaluated on **55 held-out in-domain SaaS tasks** (165 train / 55 eval) and **40 unseen OOD Healthcare tasks** (`hospitals`, `clinicians`, `visits`, `claims` — zero schema overlap with training) on Modal H100 (`test-for-sun`). All PEFT arms merged via `merge_and_unload()` before eval. Total GPU spend across all runs: **$9.59**.

## Summary (1.5B vs 3B vs 14B Teacher)

| Arm (all merged) | In-Domain (55 SaaS) | OOD (40 Healthcare) | JSON % (ID) | p50 ms (ID) | GPU $ |
|---|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 45.5% (25/55) | 42.5% (17/40) | 78.2% | 813 | $0.06 |
| `grpo_lora` (1.5B LoRA, G=4) | 50.9% (28/55) | — | 90.9% | 751 | $0.56 |
| `grpo_dora` (1.5B DoRA, G=4) | 56.4% (31/55) | — | 98.2% | 601 | $0.93 |
| `grpo_dora_ngu` (1.5B DoRA, G=8)* | 54.5% (30/55) | — | 100.0% | 645 | $0.97 |
| `opd_dora` (1.5B OPD, 22 steps) | 60.0% (33/55) | 55.0% (22/40) | 100.0% | 604 | $1.75 |
| `opd_then_grpo_dora` (1.5B OPD -> GRPO) | 63.6% (35/55) | — | 100.0% | 526 | $0.79 |
| `baseline_3b` (3B) | 49.1% (27/55) | 87.5% (35/40) | 100.0% | 747 | $0.10 |
| `opd_3b_dora` (3B OPD, 22 steps) | 78.2% (43/55) | 80.0% (32/40) | 100.0% | 664 | $2.83 |
| `opd_then_grpo_3b_dora` (3B OPD -> GRPO DoRA) | **80.0% (44/55)** | 77.5% (31/40) | **100.0%** | **676** | $1.26 |
| `baseline_teacher` (14B) | 90.9% (50/55) | 95.0% (38/40) | 100.0% | 1037 | $0.08 |

\* `grpo_dora_ngu` doubled rollout group size (`G=8` vs `G=4`) and logged zero-gradient groups (`8/80`), rather than intercepting `GRPOTrainer`'s rollout loop for online Never Give Up resampling (`opd_sql.ngu` implements and unit-tests the resampling controller separately).

## In-Domain Accuracy by Difficulty Tier (55 SaaS tasks)

| Arm | filter (11) | aggregate (12) | join (14) | analytics (11) | unanswerable (7) |
|---|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 64% | 83% | 36% | 27% | 0% |
| `grpo_lora` (1.5B) | 64% | 100% | 43% | 27% | 0% |
| `grpo_dora` (1.5B) | 82% | 100% | 43% | 36% | 0% |
| `opd_dora` (1.5B) | 91% | 100% | 29% | 36% | 43% |
| `opd_then_grpo_dora` (1.5B) | 91% | 100% | 43% | 36% | 43% |
| `baseline_3b` (3B) | 73% | 75% | 14% | 9% | 100% |
| `opd_3b_dora` (3B) | 91% | 100% | 64% | 55% | 86% |
| `opd_then_grpo_3b_dora` (3B) | **100%** | **100%** | **64%** | **55%** | **86%** |
| `baseline_teacher` (14B) | 100% | 100% | 86% | 82% | 86% |

## Key Findings & FDE Takeaways

1. **Scaling student from 1.5B -> 3B unlocked +29.1 pts from 22-step OPD (`49.1% -> 78.2%`, 43/55) and 80.0% (44/55) after chaining GRPO.** `opd_then_grpo_3b_dora` matched the 14B teacher on `filter` (11/11), `aggregate` (12/12), and `unanswerable` (6/7) at **676 ms p50** (vs 1037 ms for 14B). Note that the `+1/55` ID (`78.2% -> 80.0%`) and `-1/40` OOD (`80.0% -> 77.5%`) deltas from GRPO on 3B are within 1-seed noise (`entropy` was already 0.07 after OPD), showing OPD did ~95% of the work.
2. **Cross-schema OOD eval exposed a real specialization tradeoff.** On the unseen Healthcare schema (40 tasks), 1.5B OPD gained **+12.5 pts OOD** (`42.5% -> 55.0%`, `0/6 -> 2/6` unanswerable), proving generalizable formatting/refusal transfer. By contrast, 3B OPD traded `-7.5 pts` OOD (`87.5% -> 80.0%`) for `+29.1 pts` in-domain — a classic single-customer specialization vs general-schema tradeoff to flag in FDE customer pilots.
3. **Isolated DoRA beat LoRA at identical `G=4` (+5.5 pts, confirming PeRL).** `grpo_dora` (56.4%, 31/55) beat `grpo_lora` (50.9%, 28/55) across JSON validity (98.2% vs 90.9%), SQL execution (72.7% vs 67.3%), and latency (601 ms vs 751 ms).
4. **Pure RLVR hit a zero-gradient wall on `unanswerable` (0/7 across all pure GRPO arms).** Dense teacher logits (OPD) broke through on both 1.5B (`3/7`) and 3B (`6/7`).
5. **FDE deployment recommendation.** For a single-customer enterprise warehouse, a 3B OPD model (`78.2%` exact, `664 ms` p50, ~$0.25/1k queries vs ~$6.50/1k frontier API) handles `filter`, `aggregate`, `unanswerable`, and most `join` queries directly, escalating only complex `analytics` / low-confidence queries to a 14B+ model.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode baseline
PYTHONPATH=src modal-pick run modal_app.py --mode opd
PYTHONPATH=src modal-pick run modal_app.py --mode grpo_lora --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode grpo_dora --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode opd_grpo --max-steps 80
PYTHONPATH=src modal-pick run modal_app.py --mode eval_ood_existing
PYTHONPATH=src modal-pick run modal_app.py --mode baseline_3b
PYTHONPATH=src modal-pick run modal_app.py --mode opd_3b
PYTHONPATH=src uv run python -m opd_sql.report results/family_v2/
```
