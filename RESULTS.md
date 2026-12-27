# Results: Enterprise SQL + JSON Tool-Calling Distillation & RLVR

## Replay across databases

The table compares saved answers on the held-out SaaS split. Each column counts correct responses out of 55. We kept the model outputs fixed and changed the synthetic data.

| Model | Original database | All 51 databases |
|---|---:|---:|
| 1.5B baseline | 31 | 31 |
| 3B baseline | 24 | 23 |
| 3B OPD | 34 | 29 |
| 3B OPD then GRPO | 36 | 31 |
| 14B teacher | 52 | 51 |

The 3B OPD model excluded accounts with zero errors when calculating monthly API error rates. That reduced the denominator whenever those accounts made calls. Five months happened to contain no such accounts in the original database. All five queries failed on other data. The baseline also lost one answer because it omitted the paid invoice filter.

Across the three saved GRPO training seeds, the models trained on all tasks scored 31, 31 and 31. The models trained on selected tasks scored 33, 33 and 32. All six scored 33/40 on healthcare. These models used the original training rewards.

The evaluation uses SaaS seeds 0 through 50 and healthcare seeds 0 through 49 plus 99. It checks the original seed first (42 or 99). A mismatch or SQL error ends the check. A passing query can still be wrong on inputs the generator never produces. Several tables, including hospitals, stay fixed across seeds.

New GRPO runs use separate training seeds 100 through 107. Replaying 2,640 saved training samples changed the number of tasks with both correct and incorrect samples from 62 to 63. Future focused runs select tasks using those new scores. New outputs go under `results/all_seeds_v1/`. The saved JSON files below retain the original scores.

## Historical results on one database per schema

Updated 27 December 2026. In the first version, 36 of the 55 evaluation tasks shared a query template with training. The scorer also rejected some correct unrounded numbers. The current split keeps each SQL family entirely in training or evaluation. The 3B arms were retrained on it, and every saved answer below was scored with the fixed scorer.

| Arm | SaaS (55 held-out tasks) | Healthcare (40 tasks, different schema) | GPU $ |
|---|---:|---:|---:|
| `baseline_student` (1.5B) | 56.4% (31/55) | not rerun | $0.11 |
| `baseline_3b` (3B) | 43.6% (24/55) | 87.5% (35/40) | $0.08 |
| `opd_3b_dora` (3B OPD, 22 steps) | 61.8% (34/55) | 82.5% (33/40) | $3.05 |
| `opd_then_grpo_3b_dora` (3B OPD, then GRPO) | 65.5% (36/55) | 82.5% (33/40) | $1.26 |
| `baseline_teacher` (14B) | 94.5% (52/55) | not rerun | $0.15 |

The scorer accepts an object inside prose or a code fence when it grades the answer. Strict JSON validity requires the entire response to be one JSON object. The 1.5B baseline returned 16 standalone objects in 55 responses (29.1%). The scorer recovered another 32 (58.2%). The original files retain their historical flags. The report recalculates both rates from the saved text.

1. OPD raised the 3B student from 24 to 34 correct answers out of 55. It fixed 12 and broke 2.
2. GRPO added 2 correct answers and lost none. That is too small a change to separate from chance with one seed. In the logged steps, on average 73% of its rollout groups had identical rewards, so they gave no training signal.
3. The gap to the teacher is larger than first reported: 16 answers after OPD and GRPO, compared with 6 in the first version.
4. Neither step helped on the healthcare schema. The 3B student went from 35 to 33 correct after OPD and stayed there after GRPO.
5. OPD made the 3B student worse at declining unanswerable questions, from 7 of 7 to 5 of 7.

| Arm | filter (11) | aggregate (12) | join (14) | analytics (11) | unanswerable (7) |
|---|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 9 | 10 | 5 | 7 | 0 |
| `baseline_3b` (3B) | 5 | 9 | 2 | 1 | 7 |
| `opd_3b_dora` (3B) | 5 | 12 | 5 | 7 | 5 |
| `opd_then_grpo_3b_dora` (3B) | 5 | 12 | 7 | 7 | 5 |
| `baseline_teacher` (14B) | 10 | 12 | 13 | 11 | 6 |

These results use one seed. The 1.5B training arms have not been rerun on this split. Latency is left out because it varied by about 2x between containers for the same model size. The baseline and OPD runs were first saved with the old scorer. Their stored scores were recomputed from the saved answers, and each file records the scorer commit and how many rows changed. GRPO trained with the fixed scorer as its reward. These runs cost $4.65.

### Why GRPO had little to learn from

We sampled the 3B OPD model 16 times on each of the 165 training tasks, with the same sampling settings as GRPO.

| Training tasks | Count |
|---|---:|
| Always right | 80 |
| Sometimes right | 62 |
| Always wrong | 23 |

GRPO learns only when answers in a group earn different rewards. For groups of four, these samples predict that 71% give no signal. The GRPO run logged 73%. In 59% of groups every answer is right, and in 12% every answer is wrong with the same reward.

The NGU sampler retries groups where every answer is wrong. Those are 17% of groups, and most come from the 23 tasks with no correct answer in 16 tries. At most about 4% of groups are all wrong on a task the model can sometimes solve. For this model and task set, skipping tasks it already solves should help more than connecting the sampler. The next section tests that.

At least two of the always-wrong tasks may fail on a detail that the question does not state, such as returning an extra ID column.

The saved samples are in `results/diagnostics/opd_3b_rollout_difficulty.json`. The run cost $0.76. An earlier attempt failed while returning its results and was repeated.

### Training GRPO only on tasks it sometimes gets right

Both arms start from the same 3B OPD model and train for 80 steps. One uses all 165 training tasks. The other uses only the 62 "sometimes right" tasks. Each ran with seeds 42, 43 and 44.

| Correct answers by seed | SaaS (55) | Mean | Healthcare (40) | Groups with no signal |
|---|---:|---:|---:|---:|
| 3B OPD, before GRPO | 34 | 34 | 33 | n/a |
| GRPO on all 165 tasks | 36, 36, 34 | 35.3 | 33, 33, 33 | 73% |
| GRPO on 62 selected tasks | 38, 37, 37 | 37.3 | 33, 33, 33 | 52% |

The rule was committed before the runs. The selected tasks had to score at least 2 answers higher on SaaS on average and no more than 1 lower on healthcare. They scored exactly 2.0 higher, so they met the rule with no margin. All three selected-task runs beat all three full-set runs.

This is a small gain from three seeds on 55 questions. It still leaves the student about 15 answers behind the 14B teacher, and it did not change the healthcare score. The selected set drops both the always-right and always-wrong tasks, so the test does not show which removal helped.

The six runs cost $8.79. Their answers and training logs are in `results/grpo_focus/`.

## First version (shared query templates)

These scores are kept for the record. They use the old split and scorer, so do not compare them with the table above.

Evaluated on 55 held-out synthetic SaaS tasks and 40 synthetic healthcare tasks with a different schema. Training used 165 synthetic SaaS tasks. Runs used Modal H100s, and all adapter-trained models were merged before evaluation. GPU spend for the first version was $9.59.

### Summary (1.5B vs 3B vs 14B Teacher)

The original JSON column included recovered objects. The 1.5B baseline returned 20 standalone objects out of 55 and GRPO LoRA returned 26. The scorer recovered another 23 and 24 respectively. The correction leaves the recorded task scores unchanged.

| Arm (all merged) | In-Domain (55 SaaS) | OOD (40 Healthcare) | Strict JSON % (ID) | p50 ms (ID) | GPU $ |
|---|---:|---:|---:|---:|---:|
| `baseline_student` (1.5B) | 45.5% (25/55) | 42.5% (17/40) | 36.4% | 813 | $0.06 |
| `grpo_lora` (1.5B LoRA, G=4) | 50.9% (28/55) | — | 47.3% | 751 | $0.56 |
| `grpo_dora` (1.5B DoRA, G=4) | 56.4% (31/55) | — | 98.2% | 601 | $0.93 |
| `grpo_dora_ngu` (1.5B DoRA, G=8)* | 54.5% (30/55) | — | 100.0% | 645 | $0.97 |
| `opd_dora` (1.5B OPD, 22 steps) | 60.0% (33/55) | 55.0% (22/40) | 100.0% | 604 | $1.75 |
| `opd_then_grpo_dora` (1.5B OPD -> GRPO) | 63.6% (35/55) | — | 100.0% | 526 | $0.79 |
| `baseline_3b` (3B) | 49.1% (27/55) | 87.5% (35/40) | 100.0% | 747 | $0.10 |
| `opd_3b_dora` (3B OPD, 22 steps) | 78.2% (43/55) | 80.0% (32/40) | 100.0% | 664 | $2.83 |
| `opd_then_grpo_3b_dora` (3B OPD -> GRPO DoRA) | **80.0% (44/55)** | 77.5% (31/40) | **100.0%** | **676** | $1.26 |
| `baseline_teacher` (14B) | 90.9% (50/55) | 95.0% (38/40) | 100.0% | 1037 | $0.08 |

\* `grpo_dora_ngu` doubled rollout group size (`G=8` vs `G=4`) and logged zero-gradient groups (`8/80`), rather than intercepting `GRPOTrainer`'s rollout loop for online Never Give Up resampling (`opd_sql.ngu` implements and unit-tests the resampling controller separately).

### In-Domain Accuracy by Difficulty Tier (55 SaaS tasks)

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

### Findings from the first version

1. The 3B student went from 49.1% to 78.2% in-domain after 22 OPD steps. Adding GRPO improved one of 55 in-domain answers and lost one of 40 healthcare answers. These results are from one seed.
2. On the healthcare schema, 1.5B OPD improved from 42.5% to 55.0%. The 3B student dropped from 87.5% to 80.0% after OPD despite improving in-domain.
3. At a rollout group size of four, DoRA scored 56.4% versus 50.9% for LoRA.
4. The pure GRPO arms got none of the seven unanswerable SaaS tasks right. After OPD, the 1.5B student got three right and the 3B student got six right.
5. The 3B OPD student reached 78.2% exact match at 664 ms p50, versus 90.9% at 1,037 ms for the 14B teacher. The benchmark did not measure a frontier API or validate production deployment.

## Reproduce

Run `PYTHONPATH=src uv run --locked python -m opd_sql.rescore results scores.csv` to replay the saved answers locally. The command prints per-run counts and creates a CSV with each answer’s saved verdict, replay verdict, reward and first failing database seed where applicable. It refuses to overwrite an existing file.

### Optional training and evaluation

Follow the [setup instructions](README.md#quickstart) first. These commands run paid GPU jobs. Review the [model licenses](README.md#data-and-licenses) before running the 3B arms.

```bash
uv run --locked --extra dev pytest -q
PYTHONPATH=src modal run modal_app.py --mode baseline
PYTHONPATH=src modal run modal_app.py --mode opd
PYTHONPATH=src modal run modal_app.py --mode grpo_lora --max-steps 80
PYTHONPATH=src modal run modal_app.py --mode grpo_dora --max-steps 80
PYTHONPATH=src modal run modal_app.py --mode grpo_dora_ngu --max-steps 80
PYTHONPATH=src modal run modal_app.py --mode opd_grpo --max-steps 80
PYTHONPATH=src modal run modal_app.py --mode eval_ood_existing
PYTHONPATH=src modal run modal_app.py --mode baseline_3b
PYTHONPATH=src modal run modal_app.py --mode opd_3b
PYTHONPATH=src modal run modal_app.py --mode opd_grpo_3b --max-steps 80
PYTHONPATH=src modal run modal_app.py --mode rollout_difficulty
PYTHONPATH=src modal run modal_app.py --mode grpo_focus
PYTHONPATH=src uv run --locked python -m opd_sql.report results/all_seeds_v1/family_v2/
```
