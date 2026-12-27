# opd-sql-distill

This benchmark compares 1.5B and 3B Qwen students against a 14B teacher on SQL and JSON tool-calling. The [results](RESULTS.md) report exact-match accuracy and latency on synthetic tasks. No frontier API was evaluated.

The training runs compare reverse-KL on-policy distillation (OPD) with verifiable-reward GRPO using LoRA and DoRA. The Never Give Up (NGU) sampler is tested separately. The `grpo_dora_ngu` run increases the rollout group size and logs all-wrong groups. It does not resample prompts during training.

## Results on held-out SQL families

We replayed each saved SQL answer on the original synthetic database and 50 more databases with the same schema. A query earns credit only if its result matches the reference on every database. We grade refusals once. The models did not generate new answers.

| Model | SaaS (55 tasks) | Healthcare (40 tasks) |
|---|---:|---:|
| 1.5B baseline | 31/55 | No saved run |
| 3B baseline | 23/55 | 35/40 |
| 3B OPD | 29/55 | 33/40 |
| 3B OPD then GRPO | 31/55 | 33/40 |
| 14B teacher | 51/55 | No saved run |

OPD gained six correct answers on SaaS and lost two on healthcare. The [results](RESULTS.md) explain why the earlier evaluation gave credit for five incorrect error rates. The original split shared query templates with training. We report it separately.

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

# 2. Replay saved answers locally. Choose a fresh output filename for each run.
PYTHONPATH=src uv run --locked python -m opd_sql.rescore results scores.csv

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
