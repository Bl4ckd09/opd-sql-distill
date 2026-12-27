# opd-sql-distill

This benchmark compares 1.5B and 3B Qwen students against a 14B teacher on SQL and JSON tool-calling. The [results](RESULTS.md) report exact-match accuracy and latency on synthetic tasks. No frontier API was evaluated.

The training runs compare reverse-KL on-policy distillation (OPD) with verifiable-reward GRPO using LoRA and DoRA. The Never Give Up (NGU) sampler is tested separately. The `grpo_dora_ngu` run increases the rollout group size and logs all-wrong groups. It does not resample prompts during training.

## Results on held-out SQL families

Updated 27 December 2026. In the first version, 36 of the 55 evaluation tasks shared a query template with training. The scorer also rejected some correct unrounded numbers. The current split keeps each SQL family entirely in training or evaluation. The 3B arms were retrained on it, and every saved answer below was scored with the fixed scorer.

| Arm | SaaS (55 held-out tasks) | Healthcare (40 tasks, different schema) | GPU $ |
|---|---:|---:|---:|
| `baseline_student` (1.5B) | 56.4% (31/55) | not rerun | $0.11 |
| `baseline_3b` (3B) | 43.6% (24/55) | 87.5% (35/40) | $0.08 |
| `opd_3b_dora` (3B OPD, 22 steps) | 61.8% (34/55) | 82.5% (33/40) | $3.05 |
| `opd_then_grpo_3b_dora` (3B OPD, then GRPO) | 65.5% (36/55) | 82.5% (33/40) | $1.26 |
| `baseline_teacher` (14B) | 94.5% (52/55) | not rerun | $0.15 |

OPD fixed 12 answers and broke 2. GRPO added 2 more, which is too few to separate from chance with one seed. Training GRPO only on tasks the model sometimes gets right averaged 37.3 of 55 over three seeds, compared with 35.3 on all tasks. Neither step helped on the healthcare schema. [RESULTS.md](RESULTS.md) has the breakdown and the first version's scores.

## Arms

1. `baseline`: Student zero-shot vs Teacher (accuracy, latency, $/1k queries)
2. `opd`: On-policy distillation (Teacher -> Student, DoRA, reverse KL)
3. `grpo_lora`: Verifiable-reward GRPO with standard LoRA
4. `grpo_dora_ngu`: DoRA GRPO with a larger rollout group and zero-gradient group statistics

## Quickstart

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or newer. The local tests and report need no GPU. To run the training or GPU evaluations, install the [Modal CLI](https://modal.com/docs/guide), run `modal setup`, and use a workspace with L4 and H100 access. GPU runs incur charges.

```bash
# 1. Local unit tests (DB, dataset, verifier, NGU sampler)
uv run --locked --extra dev pytest -q

# 2. Print the report from saved results
PYTHONPATH=src uv run --locked python -m opd_sql.report results/

# 3. Optional GPU smoke test and baseline evaluation
PYTHONPATH=src modal run modal_app.py --mode smoke
PYTHONPATH=src modal run modal_app.py --mode baseline
```

## Data and licenses

The benchmark code is [MIT licensed](LICENSE). The SQLite fixtures are generated locally with fixed seeds. The benchmark has 165 synthetic SaaS training tasks, 55 held-out SaaS tasks, and 40 tasks on a separate synthetic healthcare schema. The healthcare fixture contains no patient records. The checked-in JSON results contain scores, timings, and model completions for these fixtures. No model weights or adapters are included.

| Checkpoint | Upstream license |
|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Apache 2.0 |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE). Research and evaluation only. Commercial use requires a separate license from Alibaba Cloud. |
| [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | Apache 2.0 |

The project's MIT license does not cover the upstream checkpoints or change their terms.
The GPU commands download the checkpoints from Hugging Face.
