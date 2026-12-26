# opd-sql-distill

Can a distilled 1.5B-3B model replace a 14B teacher or frontier API on enterprise SQL + JSON tool-calling?

Evaluated on **55 held-out in-domain SaaS tasks** (165 train / 55 eval) and **40 unseen OOD Healthcare tasks** (`hospitals`, `clinicians`, `visits`, `claims`, zero schema overlap) on Modal H100 (`test-for-sun`, $9.59 total GPU spend). Full tier breakdowns and caveats live in [RESULTS.md](RESULTS.md).

## Key Results (All PEFT Arms Merged)

| Arm | In-Domain (55 SaaS) | OOD (40 Healthcare) | JSON % (ID) | p50 ms | GPU $ |
|---|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 45.5% (25/55) | 42.5% (17/40) | 78.2% | 813 | $0.06 |
| `grpo_lora` (1.5B LoRA, G=4) | 50.9% (28/55) | — | 90.9% | 751 | $0.56 |
| `grpo_dora` (1.5B DoRA, G=4) | 56.4% (31/55) | — | 98.2% | 601 | $0.93 |
| `opd_dora` (1.5B OPD, 22 steps) | 60.0% (33/55) | 55.0% (22/40) | 100.0% | 604 | $1.75 |
| `opd_then_grpo_dora` (1.5B OPD -> GRPO) | 63.6% (35/55) | — | 100.0% | 526 | $0.79 |
| `baseline_3b` (3B) | 49.1% (27/55) | 87.5% (35/40) | 100.0% | 747 | $0.10 |
| `opd_3b_dora` (3B OPD, 22 steps) | 78.2% (43/55) | 80.0% (32/40) | 100.0% | 664 | $2.83 |
| `opd_then_grpo_3b_dora` (3B OPD -> GRPO) | **80.0% (44/55)** | 77.5% (31/40) | **100.0%** | **676** | $1.26 |
| `baseline_teacher` (14B) | 90.9% (50/55) | 95.0% (38/40) | 100.0% | 1037 | $0.08 |

**Takeaways:**
- 3B reverse-KL OPD (`GKDTrainer`, `lmbda=1.0`, `beta=1.0`, DoRA) jumped +29.1 pts in-domain (`49.1% -> 78.2%`, `80.0%` after GRPO), matching the 14B teacher on `filter`, `aggregate`, and `unanswerable` at `676 ms` p50 (~$0.25/1k queries vs ~$6.50/1k frontier API).
- Isolated DoRA beat standard LoRA at identical `G=4` (+5.5 pts, confirming PeRL), while pure RLVR hit a 0/7 zero-gradient wall on `unanswerable`.
- Unseen Healthcare OOD eval exposed a real specialization tradeoff: 1.5B OPD gained +12.5 pts OOD (`42.5% -> 55.0%`), while 3B OPD traded -7.5 pts OOD (`87.5% -> 80.0%`) for +29.1 pts in-domain.

## Quickstart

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
PYTHONPATH=src modal-pick run modal_app.py --mode opd_grpo_3b --max-steps 80
PYTHONPATH=src uv run python -m opd_sql.report results/
```
