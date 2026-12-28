"""Modal runner for Enterprise SQL/JSON On-Policy Distillation (OPD) and Adaptive GRPO.

Usage:
    modal run modal_app.py --mode smoke
    modal run modal_app.py --mode baseline
    modal run modal_app.py --mode opd
    modal run modal_app.py --mode grpo_lora
    modal run modal_app.py --mode grpo_dora_ngu
    modal run modal_app.py --mode rollout_difficulty
    modal run modal_app.py --mode grpo_focus
    modal run modal_app.py --mode probe_passk
    modal run modal_app.py --mode multi_schema
    modal run modal_app.py --mode multi_grpo
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP_NAME = "opd-sql-distill"
app = modal.App(APP_NAME)

hf_cache = modal.Volume.from_name("opd-sql-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("opd-sql-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.48.0,<5.0.0",
        "trl>=0.14.0",
        "peft>=0.14.0",
        "datasets>=3.2.0",
        "accelerate>=1.2.0",
        "bitsandbytes>=0.45.0",
        "pydantic>=2.7",
    )
    .add_local_python_source("opd_sql")
)

STUDENT_ID = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_3B_ID = "Qwen/Qwen2.5-3B-Instruct"
TEACHER_ID = "Qwen/Qwen2.5-14B-Instruct"

MODAL_RATES_PER_HR = {"L4": 0.74, "L40S": 1.99, "H100": 4.29}


def _evaluate_model(
    model,
    tokenizer,
    tasks,
    arm: str,
    model_name: str,
    gpu_type: str,
    elapsed_train_s: float = 0.0,
    suite="saas",
) -> dict:
    import torch
    from opd_sql.multi_db import MultiDBVerifier

    model.eval()
    results = []
    t0_eval = time.perf_counter()

    with MultiDBVerifier(suite) as verifier:
        for task in tasks:
            prompt = tokenizer.apply_chat_template(
                task.to_messages(), tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=192,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            vr = verifier.score(task, text)
            results.append(
                {
                    "task_id": task.task_id,
                    "tier": task.tier,
                    "exact_match": vr.exact_match,
                    "reward": vr.reward,
                    "json_valid": vr.json_valid,
                    "json_recovered": vr.json_recovered,
                    "sql_safe": vr.sql_safe,
                    "sql_executed": vr.sql_executed,
                    "error": vr.error,
                    "failed_seed": vr.failed_seed,
                    "latency_ms": round(dt_ms, 1),
                    "completion": text,
                }
            )

    total_s = elapsed_train_s + (time.perf_counter() - t0_eval)
    gpu_cost = round((total_s / 3600.0) * MODAL_RATES_PER_HR.get(gpu_type, 1.99), 4)
    return {
        "arm": arm,
        "protocol": "family_v2",
        "verification": verifier.protocol,
        "model": model_name,
        "gpu": gpu_type,
        "elapsed_s": round(total_s, 1),
        "gpu_cost_usd": gpu_cost,
        "results": results,
    }


@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_smoke(limit: int = 12) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opd_sql.dataset import get_tasks

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    eval_tasks = get_tasks("eval")[:limit]
    hf_cache.commit()
    return _evaluate_model(model, tokenizer, eval_tasks, "smoke_student", STUDENT_ID, "L4")


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_baseline(which: str = "student") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opd_sql.dataset import get_tasks

    model_id = STUDENT_ID if which == "student" else TEACHER_ID
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    eval_tasks = get_tasks("eval")
    hf_cache.commit()
    return _evaluate_model(model, tokenizer, eval_tasks, f"baseline_{which}", model_id, "H100")


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_opd(epochs: int = 2, max_steps: int = -1) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from opd_sql.dataset import get_tasks

    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID, quantization_config=bnb_cfg, device_map="auto"
    )

    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    # Qwen2.5-1.5B pads vocab to 151936 while 14B pads to 152064 (same tokenizer, 128 unused pad rows)
    if student.config.vocab_size != teacher.config.vocab_size:
        student.resize_token_embeddings(teacher.config.vocab_size)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student, peft_cfg)

    train_tasks = get_tasks("train")
    train_ds = Dataset.from_list(
        [
            {
                "messages": t.to_messages()
                + [{"role": "assistant", "content": t.reference_completion()}]
            }
            for t in train_tasks
        ]
    )

    out_dir = "/checkpoints/family_v2/opd_dora"
    cfg = GKDConfig(
        output_dir=out_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        num_train_epochs=epochs,
        max_steps=max_steps,
        lmbda=1.0,  # pure on-policy student rollouts
        beta=1.0,  # reverse KL (Thinking Machines OPD recipe)
        max_new_tokens=192,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = GKDTrainer(
        model=student,
        teacher_model=teacher,
        args=cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    student.save_pretrained(out_dir)
    elapsed_train = time.perf_counter() - t0
    ckpt_vol.commit()
    hf_cache.commit()

    eval_student = student.merge_and_unload() if hasattr(student, "merge_and_unload") else student
    eval_tasks = get_tasks("eval")
    return _evaluate_model(
        eval_student, tokenizer, eval_tasks, "opd_dora", f"{STUDENT_ID}+opd", "H100", elapsed_train
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def eval_opd_merged(prior_train_s: float = 1430.9) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opd_sql.dataset import get_tasks

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.resize_token_embeddings(152064)
    model = PeftModel.from_pretrained(model, "/checkpoints/family_v2/opd_dora")
    model = model.merge_and_unload()
    eval_tasks = get_tasks("eval")
    return _evaluate_model(
        model, tokenizer, eval_tasks, "opd_dora", f"{STUDENT_ID}+opd", "H100", prior_train_s
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_grpo(
    use_dora: bool = False,
    use_ngu: bool = False,
    max_steps: int = 80,
    init_from_opd: bool = False,
) -> dict:
    import random
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from opd_sql.dataset import get_tasks
    from opd_sql.ngu import NGUStats, is_all_wrong_group
    from opd_sql.multi_db import MultiDBVerifier

    t0 = time.perf_counter()
    if init_from_opd:
        arm = "opd_then_grpo_dora"
    else:
        arm = "grpo_dora_ngu" if (use_dora and use_ngu) else ("grpo_dora" if use_dora else "grpo_lora")
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_tasks = get_tasks("train")
    task_by_q = {t.question: t for t in train_tasks}
    verifier = MultiDBVerifier("train")
    ngu_stats = NGUStats()
    rng = random.Random(42)

    train_ds = Dataset.from_list(
        [
            {
                "prompt": t.to_messages(),
                "question": t.question,
            }
            for t in train_tasks
        ]
    )

    def reward_fn(completions, question, **kwargs):
        rewards = []
        for comp, q in zip(completions, question):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            vr = verifier.score(task_by_q[q], text)
            rewards.append(vr.reward)
        if use_ngu and is_all_wrong_group(rewards):
            ngu_stats.zero_grad_groups += 1
            if rng.random() < 0.9:
                ngu_stats.resamples_triggered += 1
        ngu_stats.total_groups += 1
        return rewards

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_dora=use_dora,
        task_type="CAUSAL_LM",
    )

    out_dir = f"/checkpoints/family_v2/{arm}"
    cfg = GRPOConfig(
        output_dir=out_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=8 if use_ngu else 4,
        max_completion_length=192,
        learning_rate=1e-5,
        max_steps=max_steps,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if init_from_opd:
        # Match the resized embedding table saved in /checkpoints/family_v2/opd_dora, then merge OPD weights
        model.resize_token_embeddings(152064)
        model = PeftModel.from_pretrained(model, "/checkpoints/family_v2/opd_dora")
        model = model.merge_and_unload()
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=train_ds,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    with verifier:
        trainer.train()
    trainer.save_model(out_dir)
    elapsed_train = time.perf_counter() - t0
    ckpt_vol.commit()
    hf_cache.commit()

    eval_model = trainer.model.merge_and_unload() if hasattr(trainer.model, "merge_and_unload") else trainer.model
    eval_tasks = get_tasks("eval")
    res = _evaluate_model(
        eval_model, tokenizer, eval_tasks, arm, f"{STUDENT_ID}+{arm}", "H100", elapsed_train
    )
    res["ngu_stats"] = {
        "total_groups": ngu_stats.total_groups,
        "zero_grad_groups": ngu_stats.zero_grad_groups,
        "resamples_triggered": ngu_stats.resamples_triggered,
    }
    return res


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_ood_eval(arm: str, base_model: str, adapter_dir: str | None = None, resized_vocab: bool = False) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opd_sql.ood_db import OOD_TASKS

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if resized_vocab:
        model.resize_token_embeddings(152064)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    hf_cache.commit()
    return _evaluate_model(
        model, tokenizer, OOD_TASKS, f"{arm}_ood", base_model, "H100", suite="health"
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_3b_pipeline(
    stage: str = "baseline",
    max_steps: int = 80,
    seed: int | None = None,
    task_ids: list[str] | None = None,
    arm_name: str | None = None,
) -> dict:
    """Run baseline, OPD (22 steps, DoRA), or OPD->GRPO (80 steps, DoRA) for Qwen2.5-3B-Instruct,
    returning both in-domain (55 SaaS) and OOD (40 Healthcare) eval dicts."""
    if stage != "opd_grpo" and (seed is not None or task_ids is not None or arm_name is not None):
        raise ValueError("seed, task_ids, and arm_name apply only to stage opd_grpo")

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer
    from opd_sql.dataset import get_tasks
    from opd_sql.ood_db import OOD_TASKS
    from opd_sql.multi_db import MultiDBVerifier

    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_3B_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    elapsed_train = 0.0
    if stage == "baseline":
        arm = "baseline_3b"
        eval_model = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
    elif stage == "opd":
        arm = "opd_3b_dora"
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        teacher = AutoModelForCausalLM.from_pretrained(
            TEACHER_ID, quantization_config=bnb_cfg, device_map="auto"
        )
        student = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        if student.config.vocab_size != teacher.config.vocab_size:
            student.resize_token_embeddings(teacher.config.vocab_size)
        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_dora=True,
            task_type="CAUSAL_LM",
        )
        student = get_peft_model(student, peft_cfg)
        train_ds = Dataset.from_list(
            [
                {"messages": t.to_messages() + [{"role": "assistant", "content": t.reference_completion()}]}
                for t in get_tasks("train")
            ]
        )
        out_dir = "/checkpoints/family_v2/opd_3b_dora"
        cfg = GKDConfig(
            output_dir=out_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-5,
            num_train_epochs=2,
            lmbda=1.0,
            beta=1.0,
            max_new_tokens=192,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
        )
        trainer = GKDTrainer(
            model=student,
            teacher_model=teacher,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )
        trainer.train()
        student.save_pretrained(out_dir)
        elapsed_train = time.perf_counter() - t0
        ckpt_vol.commit()
        eval_model = student.merge_and_unload()
    elif stage == "opd_grpo":
        if seed is not None:
            transformers.set_seed(seed)
        arm = arm_name if arm_name is not None else "opd_then_grpo_3b_dora"
        base = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        base.resize_token_embeddings(152064)
        merged_opd = PeftModel.from_pretrained(base, "/checkpoints/family_v2/opd_3b_dora").merge_and_unload()

        train_tasks = get_tasks("train")
        if task_ids is not None:
            if not task_ids:
                raise ValueError("task_ids is empty")
            train_id_set = {t.task_id for t in train_tasks}
            unknown = [tid for tid in task_ids if tid not in train_id_set]
            if unknown:
                raise ValueError(f"task_ids not in train: {unknown}")
            wanted = set(task_ids)
            train_tasks = [t for t in train_tasks if t.task_id in wanted]
        task_by_q = {t.question: t for t in train_tasks}
        verifier = MultiDBVerifier("train")
        train_ds = Dataset.from_list([{"prompt": t.to_messages(), "question": t.question} for t in train_tasks])

        def reward_fn(completions, question, **kwargs):
            rewards = []
            for comp, q in zip(completions, question):
                text = comp[0]["content"] if isinstance(comp, list) else str(comp)
                rewards.append(verifier.score(task_by_q[q], text).reward)
            return rewards

        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_dora=True,
            task_type="CAUSAL_LM",
        )
        out_dir = f"/checkpoints/family_v2/{arm}"
        cfg_kw = dict(
            output_dir=out_dir,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            num_generations=4,
            max_completion_length=192,
            learning_rate=1e-5,
            max_steps=max_steps,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
        )
        if seed is not None:
            cfg_kw["seed"] = seed
        cfg = GRPOConfig(**cfg_kw)
        trainer = GRPOTrainer(
            model=merged_opd,
            reward_funcs=reward_fn,
            args=cfg,
            train_dataset=train_ds,
            peft_config=peft_cfg,
            processing_class=tokenizer,
        )
        with verifier:
            trainer.train()
        trainer.save_model(out_dir)
        elapsed_train = time.perf_counter() - t0
        ckpt_vol.commit()
        eval_model = trainer.model.merge_and_unload()
    else:
        raise ValueError(f"Unknown 3B stage: {stage}")

    hf_cache.commit()
    id_res = _evaluate_model(eval_model, tokenizer, get_tasks("eval"), arm, STUDENT_3B_ID, "H100", elapsed_train)
    ood_res = _evaluate_model(
        eval_model, tokenizer, OOD_TASKS, f"{arm}_ood", STUDENT_3B_ID, "H100", 0.0, suite="health"
    )
    out = {"id": id_res, "ood": ood_res}
    if stage == "opd_grpo":
        out["train"] = {
            "seed": seed,
            "n_train_tasks": len(train_tasks),
            "task_ids": task_ids,
            "max_steps": max_steps,
            "log_history": trainer.state.log_history,
            "trl": str(trl.__version__),
            "transformers": str(transformers.__version__),
            "torch": str(torch.__version__),
        }
        out = json.loads(json.dumps(out))
    return out


def _generation_settings(cfg) -> dict:
    return {
        "temperature": getattr(cfg, "temperature", None),
        "top_p": getattr(cfg, "top_p", None),
        "top_k": getattr(cfg, "top_k", None),
        "repetition_penalty": getattr(cfg, "repetition_penalty", None),
        "max_new_tokens": getattr(cfg, "max_new_tokens", None),
    }


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_rollout_difficulty(samples: int = 16) -> dict:
    """Sample GRPO-matched rollouts on the 165 train tasks with the merged 3B OPD model."""
    import copy

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from opd_sql.dataset import get_tasks
    from opd_sql.multi_db import MultiDBVerifier

    t0 = time.perf_counter()
    transformers.set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_3B_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base.resize_token_embeddings(152064)
    merged_opd = PeftModel.from_pretrained(base, "/checkpoints/family_v2/opd_3b_dora").merge_and_unload()

    train_tasks = get_tasks("train")
    train_ds = Dataset.from_list([{"prompt": t.to_messages(), "question": t.question} for t in train_tasks])

    def reward_fn(completions, **kwargs):
        return [0.0] * len(completions)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    cfg = GRPOConfig(
        output_dir="/tmp/opd_3b_rollout_difficulty",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=192,
        learning_rate=1e-5,
        max_steps=1,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=merged_opd,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=train_ds,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    if not hasattr(trainer, "generation_config"):
        raise RuntimeError("GRPOTrainer has no generation_config; refusing to sample with a fallback")

    gen_cfg = copy.copy(trainer.generation_config)
    if getattr(gen_cfg, "num_return_sequences", 1) not in (None, 1):
        gen_cfg.num_return_sequences = 1

    trainer.model.eval()
    verifier = MultiDBVerifier("train")
    rows = []
    tasks_per_batch = 4
    max_prompt_length = getattr(trainer, "max_prompt_length", None)
    with verifier:
        for start in range(0, len(train_tasks), tasks_per_batch):
            chunk = train_tasks[start : start + tasks_per_batch]
            prompts = []
            owners = []
            for task in chunk:
                text = tokenizer.apply_chat_template(
                    task.to_messages(), tokenize=False, add_generation_prompt=True
                )
                prompts.extend([text] * samples)
                owners.extend([task] * samples)
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
            )
            if max_prompt_length is not None and inputs["input_ids"].shape[1] > max_prompt_length:
                inputs["input_ids"] = inputs["input_ids"][:, -max_prompt_length:]
                inputs["attention_mask"] = inputs["attention_mask"][:, -max_prompt_length:]
            device = trainer.model.device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = trainer.model.generate(**inputs, generation_config=gen_cfg)
            prompt_len = inputs["input_ids"].shape[1]
            scored = {task.task_id: {"rewards": [], "exact": [], "completions": []} for task in chunk}
            for i, task in enumerate(owners):
                completion = tokenizer.decode(out[i][prompt_len:], skip_special_tokens=True)
                vr = verifier.score(task, completion)
                bucket = scored[task.task_id]
                bucket["rewards"].append(vr.reward)
                bucket["exact"].append(vr.exact_match)
                bucket["completions"].append(completion)
            for task in chunk:
                bucket = scored[task.task_id]
                rows.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "rewards": bucket["rewards"],
                        "exact": bucket["exact"],
                        "completions": bucket["completions"],
                    }
                )

    elapsed_s = time.perf_counter() - t0
    hf_cache.commit()
    gpu = "H100"
    return json.loads(json.dumps({
        "rows": rows,
        "model": f"{STUDENT_3B_ID}+opd_3b_dora",
        "gpu": gpu,
        "elapsed_s": round(elapsed_s, 1),
        "gpu_cost_usd": round((elapsed_s / 3600.0) * MODAL_RATES_PER_HR[gpu], 4),
        "samples": samples,
        "verification": verifier.protocol,
        "generation": {
            "trainer": _generation_settings(trainer.generation_config),
            "model": _generation_settings(trainer.model.generation_config),
        },
        "versions": {
            "trl": str(trl.__version__),
            "transformers": str(transformers.__version__),
            "torch": str(torch.__version__),
        },
    }))


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_probe_passk(
    k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> dict:
    """Run pass@k, schema-grounding, and 1-turn execution-retry probe on base 3B and OPD 3B."""
    import gc

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opd_sql.dataset import get_tasks
    from opd_sql.multi_db import MultiDBVerifier
    from opd_sql.ood_db import OOD_TASKS
    from opd_sql.probe import (
        build_messages,
        build_retry_messages,
        check_executable,
        select_majority_candidate,
        summarize_probe_arm,
    )

    t0 = time.perf_counter()
    transformers.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_3B_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    suites = {
        "saas": get_tasks("eval"),
        "health": list(OOD_TASKS),
    }

    def _generate_greedy(model, msgs: list[dict[str, str]]) -> str:
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(gen_ids, skip_special_tokens=True)

    def _generate_samples_batch(model, prompts: list[str]) -> list[str]:
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return [
            tokenizer.decode(out[i][prompt_len:], skip_special_tokens=True)
            for i in range(len(prompts))
        ]

    def _eval_arm(model, model_key: str, prompt_style: str, suite: str) -> dict:
        tasks = suites[suite]
        tasks_by_id = {t.task_id: t for t in tasks}
        rows = []
        with MultiDBVerifier(suite) as verifier:
            dev_conn = verifier._database(verifier.seeds[0])

            # 1. Batched k-sample generation (4 tasks * k samples per batch)
            samples_by_id: dict[str, list[str]] = {}
            tasks_per_batch = 4
            for start in range(0, len(tasks), tasks_per_batch):
                chunk = tasks[start : start + tasks_per_batch]
                prompts = []
                owners = []
                for task in chunk:
                    msgs = build_messages(task, suite, prompt_style)
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    prompts.extend([text] * k)
                    owners.extend([task.task_id] * k)
                decoded = _generate_samples_batch(model, prompts)
                for tid, comp in zip(owners, decoded):
                    samples_by_id.setdefault(tid, []).append(comp)

            # 2. Greedy + 1-turn execution retry + scoring
            for task in tasks:
                msgs = build_messages(task, suite, prompt_style)
                greedy_text = _generate_greedy(model, msgs)
                greedy_vr = verifier.score(task, greedy_text)

                ok_exec, feedback, _ = check_executable(dev_conn, greedy_text)
                if not ok_exec:
                    retry_msgs = build_retry_messages(msgs, greedy_text, feedback or "invalid")
                    retry_text = _generate_greedy(model, retry_msgs)
                    retry_vr = verifier.score(task, retry_text)
                    retry_info = {
                        "triggered": True,
                        "feedback": feedback,
                        "exact_match": retry_vr.exact_match,
                        "reward": retry_vr.reward,
                        "error": retry_vr.error,
                        "failed_seed": retry_vr.failed_seed,
                        "completion": retry_text,
                    }
                else:
                    retry_info = {
                        "triggered": False,
                        "feedback": None,
                        "exact_match": greedy_vr.exact_match,
                        "reward": greedy_vr.reward,
                        "error": greedy_vr.error,
                        "failed_seed": greedy_vr.failed_seed,
                        "completion": greedy_text,
                    }

                comps = samples_by_id[task.task_id]
                sample_vrs = [verifier.score(task, c) for c in comps]
                maj_idx, n_exec = select_majority_candidate(dev_conn, comps)
                maj_vr = sample_vrs[maj_idx]

                rows.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "greedy": {
                            "exact_match": greedy_vr.exact_match,
                            "reward": greedy_vr.reward,
                            "json_valid": greedy_vr.json_valid,
                            "error": greedy_vr.error,
                            "failed_seed": greedy_vr.failed_seed,
                            "completion": greedy_text,
                        },
                        "retry1": retry_info,
                        "maj_vote": {
                            "selected_idx": maj_idx,
                            "n_executable": n_exec,
                            "exact_match": maj_vr.exact_match,
                            "reward": maj_vr.reward,
                            "error": maj_vr.error,
                            "failed_seed": maj_vr.failed_seed,
                            "completion": comps[maj_idx],
                        },
                        "oracle_pass_k": any(vr.exact_match for vr in sample_vrs),
                        "sample_exact": [vr.exact_match for vr in sample_vrs],
                        "sample_errors": [vr.error for vr in sample_vrs],
                    }
                )

        summary = summarize_probe_arm(rows, tasks_by_id)
        print(
            f"[{model_key} | {prompt_style} | {suite}] "
            f"greedy={summary['greedy_exact']}/{summary['n_tasks']} "
            f"retry1={summary['retry1_exact']}/{summary['n_tasks']} "
            f"maj={summary['maj_vote_exact']}/{summary['n_tasks']} "
            f"oracle@{k}={summary['oracle_pass_k']}/{summary['n_tasks']} "
            f"(fam_macro: greedy={summary['greedy_family_macro']:.3f}, oracle={summary['oracle_family_macro']:.3f})"
        )
        return {
            "model": model_key,
            "prompt_style": prompt_style,
            "suite": suite,
            "summary": summary,
            "rows": rows,
        }

    arms: dict[str, dict] = {}
    summaries: dict[str, dict] = {}

    for model_key in ("baseline_3b", "opd_3b_dora"):
        model = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        if model_key == "opd_3b_dora":
            model.resize_token_embeddings(152064)
            model = PeftModel.from_pretrained(
                model, "/checkpoints/family_v2/opd_3b_dora"
            ).merge_and_unload()
        model.eval()

        for prompt_style in ("current", "grounded"):
            for suite in ("saas", "health"):
                key = f"{model_key}__{prompt_style}__{suite}"
                arm_res = _eval_arm(model, model_key, prompt_style, suite)
                arms[key] = arm_res
                summaries[key] = arm_res["summary"]

        del model
        gc.collect()
        torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - t0
    hf_cache.commit()
    gpu = "H100"
    return json.loads(
        json.dumps(
            {
                "k": k,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "gpu": gpu,
                "elapsed_s": round(elapsed_s, 1),
                "gpu_cost_usd": round((elapsed_s / 3600.0) * MODAL_RATES_PER_HR[gpu], 4),
                "summaries": summaries,
                "arms": arms,
            }
        )
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=5400,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_multi_schema_arm(
    arm: str = "sft_multi",
    seed: int = 42,
    k: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> dict:
    """Train one multi-schema arm (sft_multi | opd_mix_bf16 | sft_then_opd_bf16)
    on 4 schemas (SaaS train + E-commerce + Logistics + HR) and evaluate greedy + maj@8
    on 51-DB replay for SaaS eval (55) and Healthcare OOD (40)."""
    import gc
    import random

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from opd_sql.dataset import get_tasks
    from opd_sql.multi_db import MultiDBVerifier
    from opd_sql.ood_db import OOD_TASKS
    from opd_sql.probe import (
        build_messages,
        select_majority_candidate,
        summarize_probe_arm,
    )
    from opd_sql.synth_schemas import get_synth_tasks

    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer

    if arm not in ("sft_multi", "opd_mix_bf16", "sft_then_opd_bf16"):
        raise ValueError(f"Unknown multi-schema arm: {arm}")

    t0 = time.perf_counter()
    transformers.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_3B_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    all_train = list(get_tasks("train")) + list(get_synth_tasks())
    rng = random.Random(seed)
    rng.shuffle(all_train)
    train_ds = Dataset.from_list(
        [
            {
                "messages": t.to_messages()
                + [{"role": "assistant", "content": t.reference_completion()}]
            }
            for t in all_train
        ]
    )

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    out_dir = f"/checkpoints/multi_v1/{arm}"

    if arm == "sft_multi":
        student = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        student = get_peft_model(student, peft_cfg)
        cfg = SFTConfig(
            output_dir=out_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=5e-5,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            num_train_epochs=3,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=seed,
        )
        trainer = SFTTrainer(
            model=student,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )
        trainer.train()
        student.save_pretrained(out_dir)
        log_history = trainer.state.log_history
        ckpt_vol.commit()
        eval_model = student.merge_and_unload()
    else:
        # BF16 14B teacher (fits on 80GB H100 alongside 3B student without 4-bit quantization loss)
        teacher = AutoModelForCausalLM.from_pretrained(
            TEACHER_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        teacher.eval()

        student = AutoModelForCausalLM.from_pretrained(
            STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
        if arm == "sft_then_opd_bf16":
            ckpt_vol.reload()
            student = PeftModel.from_pretrained(
                student, "/checkpoints/multi_v1/sft_multi"
            ).merge_and_unload()
        if student.config.vocab_size != teacher.config.vocab_size:
            student.resize_token_embeddings(teacher.config.vocab_size)
        student = get_peft_model(student, peft_cfg)

        if arm == "opd_mix_bf16":
            cfg = GKDConfig(
                output_dir=out_dir,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                learning_rate=2e-5,
                max_steps=40,
                lmbda=0.5,
                beta=1.0,
                max_new_tokens=192,
                bf16=True,
                logging_steps=10,
                save_strategy="no",
                report_to="none",
                seed=seed,
            )
        else:  # sft_then_opd_bf16
            cfg = GKDConfig(
                output_dir=out_dir,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                learning_rate=1e-5,
                max_steps=25,
                lmbda=1.0,
                beta=1.0,
                max_new_tokens=192,
                bf16=True,
                logging_steps=5,
                save_strategy="no",
                report_to="none",
                seed=seed,
            )

        trainer = GKDTrainer(
            model=student,
            teacher_model=teacher,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )
        trainer.train()
        student.save_pretrained(out_dir)
        log_history = trainer.state.log_history
        ckpt_vol.commit()

        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        eval_model = student.merge_and_unload()

    elapsed_train = time.perf_counter() - t0
    eval_model.eval()
    hf_cache.commit()

    def _eval_suite(suite: str, tasks: list) -> dict:
        tasks_by_id = {t.task_id: t for t in tasks}
        rows = []
        with MultiDBVerifier(suite) as verifier:
            dev_conn = verifier._database(verifier.seeds[0])

            # Batched k-sample generation for maj@k and oracle@k
            samples_by_id: dict[str, list[str]] = {}
            for start in range(0, len(tasks), 4):
                chunk = tasks[start : start + 4]
                prompts, owners = [], []
                for task in chunk:
                    msgs = build_messages(task, suite, "current")
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    prompts.extend([text] * k)
                    owners.extend([task.task_id] * k)
                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                    add_special_tokens=False,
                ).to(eval_model.device)
                with torch.no_grad():
                    out = eval_model.generate(
                        **inputs,
                        max_new_tokens=192,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                plen = inputs["input_ids"].shape[1]
                for tid, seq in zip(owners, out):
                    samples_by_id.setdefault(tid, []).append(
                        tokenizer.decode(seq[plen:], skip_special_tokens=True)
                    )

            for task in tasks:
                msgs = build_messages(task, suite, "current")
                prompt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt, return_tensors="pt").to(eval_model.device)
                with torch.no_grad():
                    out = eval_model.generate(
                        **inputs,
                        max_new_tokens=192,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                greedy_text = tokenizer.decode(
                    out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )
                greedy_vr = verifier.score(task, greedy_text)

                comps = samples_by_id[task.task_id]
                sample_vrs = [verifier.score(task, c) for c in comps]
                maj_idx, n_exec = select_majority_candidate(dev_conn, comps)
                maj_vr = sample_vrs[maj_idx]

                rows.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "greedy": {
                            "exact_match": greedy_vr.exact_match,
                            "reward": greedy_vr.reward,
                            "json_valid": greedy_vr.json_valid,
                            "error": greedy_vr.error,
                            "failed_seed": greedy_vr.failed_seed,
                            "completion": greedy_text,
                        },
                        "retry1": {
                            "triggered": False,
                            "exact_match": greedy_vr.exact_match,
                        },
                        "maj_vote": {
                            "selected_idx": maj_idx,
                            "n_executable": n_exec,
                            "exact_match": maj_vr.exact_match,
                            "reward": maj_vr.reward,
                            "error": maj_vr.error,
                            "failed_seed": maj_vr.failed_seed,
                            "completion": comps[maj_idx],
                        },
                        "oracle_pass_k": any(vr.exact_match for vr in sample_vrs),
                        "sample_exact": [vr.exact_match for vr in sample_vrs],
                    }
                )

        summary = summarize_probe_arm(rows, tasks_by_id)
        print(
            f"[{arm} | {suite}] greedy={summary['greedy_exact']}/{summary['n_tasks']} "
            f"(fam={summary['greedy_family_macro']:.3f}) "
            f"maj@{k}={summary['maj_vote_exact']}/{summary['n_tasks']} "
            f"oracle@{k}={summary['oracle_pass_k']}/{summary['n_tasks']} "
            f"strict_json={summary['greedy_strict_json']:.3f}"
        )
        return {"suite": suite, "summary": summary, "rows": rows}

    saas_eval = _eval_suite("saas", get_tasks("eval"))
    health_eval = _eval_suite("health", list(OOD_TASKS))
    total_s = time.perf_counter() - t0
    gpu = "H100"
    return json.loads(
        json.dumps(
            {
                "arm": arm,
                "n_train_tasks": len(all_train),
                "seed": seed,
                "k": k,
                "gpu": gpu,
                "train_s": round(elapsed_train, 1),
                "elapsed_s": round(total_s, 1),
                "gpu_cost_usd": round((total_s / 3600.0) * MODAL_RATES_PER_HR[gpu], 4),
                "versions": {
                    "trl": str(trl.__version__),
                    "transformers": str(transformers.__version__),
                    "torch": str(torch.__version__),
                },
                "log_history": log_history,
                "saas": saas_eval,
                "health": health_eval,
            }
        )
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=5400,
    volumes={"/root/.cache/huggingface": hf_cache, "/checkpoints": ckpt_vol},
)
def run_multi_grpo(
    init_checkpoint: str = "/checkpoints/multi_v1/opd_mix_bf16",
    max_steps: int = 60,
    seed: int = 42,
    k_filter: int = 8,
    k_eval: int = 8,
) -> dict:
    """Online difficulty-filtered multi-schema GRPO on top of opd_mix_bf16
    using CounterexampleVerifier(shaped=True), evaluated on counterexample + 51-DB replay."""
    import random

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from opd_sql.counterexample import CounterexampleVerifier, MultiSchemaRewardVerifier
    from opd_sql.dataset import get_tasks
    from opd_sql.ood_db import OOD_TASKS
    from opd_sql.probe import (
        build_messages,
        select_majority_candidate,
        summarize_probe_arm,
    )
    from opd_sql.synth_schemas import get_synth_tasks

    t0 = time.perf_counter()
    transformers.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_3B_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ckpt_vol.reload()
    base = AutoModelForCausalLM.from_pretrained(
        STUDENT_3B_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base.resize_token_embeddings(152064)
    merged = PeftModel.from_pretrained(base, init_checkpoint).merge_and_unload()
    merged.eval()

    all_train = list(get_tasks("train")) + list(get_synth_tasks())
    task_by_id = {t.task_id: t for t in all_train}

    # Step 1: Online difficulty pre-filter on all 532 tasks (keep mixed-reward tasks)
    t_filt = time.perf_counter()
    mixed_tasks = []
    n_always_right = 0
    n_always_wrong = 0
    with MultiSchemaRewardVerifier(shaped=True) as verifier:
        for start in range(0, len(all_train), 8):
            chunk = all_train[start : start + 8]
            prompts, owners = [], []
            for task in chunk:
                text = tokenizer.apply_chat_template(
                    task.to_messages(), tokenize=False, add_generation_prompt=True
                )
                prompts.extend([text] * k_filter)
                owners.extend([task.task_id] * k_filter)
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            ).to(merged.device)
            with torch.no_grad():
                out = merged.generate(
                    **inputs,
                    max_new_tokens=192,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
            plen = inputs["input_ids"].shape[1]
            by_tid: dict[str, list[float]] = {t.task_id: [] for t in chunk}
            exact_by_tid: dict[str, list[bool]] = {t.task_id: [] for t in chunk}
            for tid, seq in zip(owners, out):
                comp = tokenizer.decode(seq[plen:], skip_special_tokens=True)
                vr = verifier.score(task_by_id[tid], comp)
                by_tid[tid].append(vr.reward)
                exact_by_tid[tid].append(vr.exact_match)
            for task in chunk:
                ex = exact_by_tid[task.task_id]
                rw = by_tid[task.task_id]
                if all(ex):
                    n_always_right += 1
                elif len(set(rw)) > 1:
                    mixed_tasks.append(task)
                else:
                    n_always_wrong += 1

    filter_s = round(time.perf_counter() - t_filt, 1)
    print(
        f"[multi_grpo filter] total={len(all_train)} always_right={n_always_right} "
        f"mixed={len(mixed_tasks)} always_wrong={n_always_wrong} ({filter_s}s)"
    )
    if len(mixed_tasks) < 16:
        mixed_tasks = all_train

    rng = random.Random(seed)
    rng.shuffle(mixed_tasks)
    train_ds = Dataset.from_list(
        [{"prompt": t.to_messages(), "task_id": t.task_id} for t in mixed_tasks]
    )

    # Step 2: Focused GRPO with shaped counterexample + multi-schema verifier
    grpo_verifier = MultiSchemaRewardVerifier(shaped=True)
    zero_var_groups = 0
    total_groups = 0

    def reward_fn(completions, task_id, **kwargs):
        nonlocal zero_var_groups, total_groups
        rewards = []
        for comp, tid in zip(completions, task_id):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            rewards.append(grpo_verifier.score(task_by_id[tid], text).reward)
        total_groups += 1
        if len(set(rewards)) <= 1:
            zero_var_groups += 1
        return rewards

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    out_dir = "/checkpoints/multi_v1/opd_mix_then_grpo"
    cfg = GRPOConfig(
        output_dir=out_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=8,
        max_completion_length=192,
        learning_rate=5e-6,
        beta=0.04,
        max_steps=max_steps,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = GRPOTrainer(
        model=merged,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=train_ds,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    with grpo_verifier:
        trainer.train()
    trainer.save_model(out_dir)
    ckpt_vol.commit()
    elapsed_train = time.perf_counter() - t0
    eval_model = trainer.model.merge_and_unload()
    eval_model.eval()
    hf_cache.commit()

    # Step 3: Evaluate on Counterexample + 51-DB replay (greedy + maj@8 + oracle@8)
    def _eval_suite(suite: str, tasks: list) -> dict:
        tasks_by_id = {t.task_id: t for t in tasks}
        rows = []
        with CounterexampleVerifier(suite, include_seeds=True, shaped=False) as verifier:
            dev_conn = verifier._get_seed(verifier.seeds[0])

            samples_by_id: dict[str, list[str]] = {}
            for start in range(0, len(tasks), 4):
                chunk = tasks[start : start + 4]
                prompts, owners = [], []
                for task in chunk:
                    msgs = build_messages(task, suite, "current")
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    prompts.extend([text] * k_eval)
                    owners.extend([task.task_id] * k_eval)
                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                    add_special_tokens=False,
                ).to(eval_model.device)
                with torch.no_grad():
                    out = eval_model.generate(
                        **inputs,
                        max_new_tokens=192,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                plen = inputs["input_ids"].shape[1]
                for tid, seq in zip(owners, out):
                    samples_by_id.setdefault(tid, []).append(
                        tokenizer.decode(seq[plen:], skip_special_tokens=True)
                    )

            for task in tasks:
                msgs = build_messages(task, suite, "current")
                prompt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt, return_tensors="pt").to(eval_model.device)
                with torch.no_grad():
                    out = eval_model.generate(
                        **inputs,
                        max_new_tokens=192,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                greedy_text = tokenizer.decode(
                    out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )
                greedy_vr = verifier.score(task, greedy_text)

                comps = samples_by_id[task.task_id]
                sample_vrs = [verifier.score(task, c) for c in comps]
                maj_idx, n_exec = select_majority_candidate(dev_conn, comps)
                maj_vr = sample_vrs[maj_idx]

                rows.append(
                    {
                        "task_id": task.task_id,
                        "tier": task.tier,
                        "greedy": {
                            "exact_match": greedy_vr.exact_match,
                            "reward": greedy_vr.reward,
                            "json_valid": greedy_vr.json_valid,
                            "error": greedy_vr.error,
                            "failed_seed": greedy_vr.failed_seed,
                            "completion": greedy_text,
                        },
                        "retry1": {
                            "triggered": False,
                            "exact_match": greedy_vr.exact_match,
                        },
                        "maj_vote": {
                            "selected_idx": maj_idx,
                            "n_executable": n_exec,
                            "exact_match": maj_vr.exact_match,
                            "reward": maj_vr.reward,
                            "error": maj_vr.error,
                            "failed_seed": maj_vr.failed_seed,
                            "completion": comps[maj_idx],
                        },
                        "oracle_pass_k": any(vr.exact_match for vr in sample_vrs),
                        "sample_exact": [vr.exact_match for vr in sample_vrs],
                    }
                )

        summary = summarize_probe_arm(rows, tasks_by_id)
        print(
            f"[opd_mix_then_grpo | {suite}] greedy={summary['greedy_exact']}/{summary['n_tasks']} "
            f"(fam={summary['greedy_family_macro']:.3f}) "
            f"maj@{k_eval}={summary['maj_vote_exact']}/{summary['n_tasks']} "
            f"oracle@{k_eval}={summary['oracle_pass_k']}/{summary['n_tasks']} "
            f"strict_json={summary['greedy_strict_json']:.3f}"
        )
        return {"suite": suite, "summary": summary, "rows": rows}

    saas_eval = _eval_suite("saas", get_tasks("eval"))
    health_eval = _eval_suite("health", list(OOD_TASKS))
    total_s = time.perf_counter() - t0
    gpu = "H100"
    return json.loads(
        json.dumps(
            {
                "arm": "opd_mix_then_grpo",
                "init_checkpoint": init_checkpoint,
                "max_steps": max_steps,
                "seed": seed,
                "filter_stats": {
                    "total": len(all_train),
                    "always_right": n_always_right,
                    "mixed": len(mixed_tasks),
                    "always_wrong": n_always_wrong,
                    "filter_s": filter_s,
                },
                "grpo_stats": {
                    "total_groups": total_groups,
                    "zero_var_groups": zero_var_groups,
                },
                "gpu": gpu,
                "train_s": round(elapsed_train, 1),
                "elapsed_s": round(total_s, 1),
                "gpu_cost_usd": round((total_s / 3600.0) * MODAL_RATES_PER_HR[gpu], 4),
                "versions": {
                    "trl": str(trl.__version__),
                    "transformers": str(transformers.__version__),
                    "torch": str(torch.__version__),
                },
                "log_history": trainer.state.log_history,
                "saas": saas_eval,
                "health": health_eval,
            }
        )
    )


@app.local_entrypoint()
def main(mode: str = "smoke", limit: int = 12, max_steps: int = 80):
    out_dir = Path("results/all_seeds_v1/family_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        res = run_smoke.remote(limit=limit)
        path = out_dir / "smoke_student.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "baseline":
        for which in ("student", "teacher"):
            res = run_baseline.remote(which=which)
            path = out_dir / f"baseline_{which}.json"
            path.write_text(json.dumps(res, indent=2))
            print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "opd":
        res = run_opd.remote()
        path = out_dir / "opd_dora.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "eval_opd_merged":
        res = eval_opd_merged.remote()
        path = out_dir / "opd_dora.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "grpo_lora":
        res = run_grpo.remote(use_dora=False, use_ngu=False, max_steps=max_steps)
        path = out_dir / "grpo_lora.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "grpo_dora":
        res = run_grpo.remote(use_dora=True, use_ngu=False, max_steps=max_steps)
        path = out_dir / "grpo_dora.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "grpo_dora_ngu":
        # Note: logs zero-grad group stats and doubles rollout group size (G=8 vs G=4);
        # online prompt resampling is unit-tested in opd_sql.ngu but not hooked into GRPOTrainer's loop.
        res = run_grpo.remote(use_dora=True, use_ngu=True, max_steps=max_steps)
        path = out_dir / "grpo_dora_ngu.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "opd_grpo":
        res = run_grpo.remote(use_dora=True, use_ngu=True, max_steps=max_steps, init_from_opd=True)
        path = out_dir / "opd_then_grpo_dora.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode == "eval_ood_existing":
        specs = [
            ("baseline_student", STUDENT_ID, None, False),
            ("opd_dora", STUDENT_ID, "/checkpoints/family_v2/opd_dora", True),
            ("baseline_teacher", TEACHER_ID, None, False),
        ]
        for arm, base_m, adir, resized in specs:
            res = run_ood_eval.remote(arm=arm, base_model=base_m, adapter_dir=adir, resized_vocab=resized)
            path = out_dir / f"{arm}_ood.json"
            path.write_text(json.dumps(res, indent=2))
            print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
    elif mode in ("baseline_3b", "opd_3b", "opd_grpo_3b"):
        stage = {"baseline_3b": "baseline", "opd_3b": "opd", "opd_grpo_3b": "opd_grpo"}[mode]
        out = run_3b_pipeline.remote(stage=stage, max_steps=max_steps)
        id_name = out["id"]["arm"]
        (out_dir / f"{id_name}.json").write_text(json.dumps(out["id"], indent=2))
        (out_dir / f"{id_name}_ood.json").write_text(json.dumps(out["ood"], indent=2))
        print(
            f"Saved {id_name}.json + {id_name}_ood.json | "
            f"cost=${out['id']['gpu_cost_usd'] + out['ood']['gpu_cost_usd']:.4f}"
        )
    elif mode == "rollout_difficulty":
        from opd_sql.difficulty import render, summarize

        res = run_rollout_difficulty.remote()
        diag_dir = out_dir.parent / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        path = diag_dir / "opd_3b_rollout_difficulty.json"
        path.write_text(json.dumps(res, indent=2))
        print(render(summarize(res["rows"])))
    elif mode == "grpo_focus":
        from opd_sql.difficulty import mixed_task_ids

        from opd_sql.multi_db import MultiDBVerifier
        from opd_sql.rescore import replay_rollouts

        diagnostic = Path("diagnostics/opd_3b_rollout_difficulty.json")
        path = out_dir.parent / diagnostic
        if not path.exists():
            path = Path("results") / diagnostic
        diag = json.loads(path.read_text())
        with MultiDBVerifier("train") as verifier:
            mixed = mixed_task_ids(replay_rollouts(diag, verifier))
        focus_dir = out_dir.parent / "grpo_focus"
        focus_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for arm, ids in (("grpo_all", None), ("grpo_focus", mixed)):
            for seed in (42, 43, 44):
                name = f"{arm}_s{seed}"
                jobs.append(
                    (
                        name,
                        run_3b_pipeline.spawn(
                            stage="opd_grpo",
                            max_steps=max_steps,
                            seed=seed,
                            task_ids=ids,
                            arm_name=name,
                        ),
                    )
                )
        failed = False
        for name, handle in jobs:
            try:
                out = handle.get()
            except Exception as exc:
                failed = True
                print(f"{name} FAILED {exc}")
                continue
            path = focus_dir / f"{name}.json"
            path.write_text(json.dumps(out, indent=2))
            id_rows = out["id"]["results"]
            ood_rows = out["ood"]["results"]
            id_exact = sum(1 for r in id_rows if r["exact_match"]) / len(id_rows)
            ood_exact = sum(1 for r in ood_rows if r["exact_match"]) / len(ood_rows)
            print(f"{name} id_exact={id_exact:.4f} ood_exact={ood_exact:.4f}")
        if failed:
            raise SystemExit(1)
    elif mode == "probe_passk":
        res = run_probe_passk.remote()
        path = out_dir.parent / "probe_passk.json"
        path.write_text(json.dumps(res, indent=2))
        print(f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} | elapsed={res['elapsed_s']}s")
        for key, s in res["summaries"].items():
            print(
                f"  {key}: greedy={s['greedy_exact']}/{s['n_tasks']} "
                f"retry1={s['retry1_exact']}/{s['n_tasks']} "
                f"maj={s['maj_vote_exact']}/{s['n_tasks']} "
                f"oracle@{res['k']}={s['oracle_pass_k']}/{s['n_tasks']}"
            )
    elif mode == "multi_schema":
        multi_dir = out_dir.parent / "multi_v1"
        multi_dir.mkdir(parents=True, exist_ok=True)

        # Spawn sft_multi and opd_mix_bf16 in parallel; run sft_then_opd_bf16 once sft_multi finishes.
        h_sft = run_multi_schema_arm.spawn(arm="sft_multi")
        h_mix = run_multi_schema_arm.spawn(arm="opd_mix_bf16")

        sft_res = h_sft.get()
        (multi_dir / "sft_multi.json").write_text(json.dumps(sft_res, indent=2))
        print(
            f"Saved sft_multi.json | cost=${sft_res['gpu_cost_usd']:.4f} "
            f"| saas={sft_res['saas']['summary']['greedy_exact']}/55 "
            f"(maj={sft_res['saas']['summary']['maj_vote_exact']}/55) "
            f"| health={sft_res['health']['summary']['greedy_exact']}/40"
        )

        h_then = run_multi_schema_arm.spawn(arm="sft_then_opd_bf16")

        for name, handle in (("opd_mix_bf16", h_mix), ("sft_then_opd_bf16", h_then)):
            res = handle.get()
            (multi_dir / f"{name}.json").write_text(json.dumps(res, indent=2))
            print(
                f"Saved {name}.json | cost=${res['gpu_cost_usd']:.4f} "
                f"| saas={res['saas']['summary']['greedy_exact']}/55 "
                f"(maj={res['saas']['summary']['maj_vote_exact']}/55) "
                f"| health={res['health']['summary']['greedy_exact']}/40"
            )
    elif mode == "multi_opd":
        multi_dir = out_dir.parent / "multi_v1"
        multi_dir.mkdir(parents=True, exist_ok=True)
        h_mix = run_multi_schema_arm.spawn(arm="opd_mix_bf16")
        h_then = run_multi_schema_arm.spawn(arm="sft_then_opd_bf16")
        for name, handle in (("opd_mix_bf16", h_mix), ("sft_then_opd_bf16", h_then)):
            res = handle.get()
            (multi_dir / f"{name}.json").write_text(json.dumps(res, indent=2))
            print(
                f"Saved {name}.json | cost=${res['gpu_cost_usd']:.4f} "
                f"| saas={res['saas']['summary']['greedy_exact']}/55 "
                f"(maj={res['saas']['summary']['maj_vote_exact']}/55) "
                f"| health={res['health']['summary']['greedy_exact']}/40"
            )
    elif mode == "multi_grpo":
        multi_dir = out_dir.parent / "multi_v1"
        multi_dir.mkdir(parents=True, exist_ok=True)
        res = run_multi_grpo.remote(max_steps=max_steps)
        path = multi_dir / "opd_mix_then_grpo.json"
        path.write_text(json.dumps(res, indent=2))
        print(
            f"Saved {path} | cost=${res['gpu_cost_usd']:.4f} "
            f"| saas={res['saas']['summary']['greedy_exact']}/55 "
            f"(maj={res['saas']['summary']['maj_vote_exact']}/55, "
            f"oracle={res['saas']['summary']['oracle_pass_k']}/55) "
            f"| health={res['health']['summary']['greedy_exact']}/40 "
            f"(maj={res['health']['summary']['maj_vote_exact']}/40)"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
