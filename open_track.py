#!/usr/bin/env python3
"""
Open Track Training Pipeline: SFT + GRPO

Phase 1: Supervised Fine-Tuning on chain-of-thought arithmetic
Phase 2: GRPO reinforcement learning on top of the SFT model
Phase 3: Test evaluation with optional rejection sampling

Usage:
    # Phase 1: SFT
    python open_track.py sft --data data/sft_train.jsonl --epochs 3

    # Phase 2: GRPO on SFT model
    python open_track.py grpo --model runs/open/sft_checkpoint --steps 500

    # Phase 3: Evaluate with rejection sampling
    python open_track.py eval --model runs/open/best_checkpoint --n-samples 16

    # Full pipeline
    python open_track.py full
"""

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_callback import ProgressCallback, TrainerCallback

import datasets as hf_datasets
hf_datasets.disable_progress_bar()
warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")

# ---------------------------------------------------------------------------
# Reward / scoring functions (same as competition)
# ---------------------------------------------------------------------------

_ALL_NUMS_RE = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def is_correct(completion, answer):
    matches = _ALL_NUMS_RE.findall(completion)
    if not matches:
        return 0.0
    last_number = int(float(matches[-1]))
    return 1.0 if last_number == answer else 0.0


def has_words(text):
    return bool(_WORD_RE.search(text))


def speedrun_score(completions, answers):
    scores = []
    for text, tgt in zip(completions, answers):
        if is_correct(text, tgt) == 0.0:
            scores.append(0.0)
        else:
            scores.append(1.0 if has_words(text) else 0.5)
    return scores


def reward_correctness(prompts, completions, answer, **kwargs):
    rewards = []
    for completion_msg, tgt_answer in zip(completions, answer):
        content = completion_msg[-1]["content"] if isinstance(completion_msg, list) else completion_msg["content"]
        rewards.append(is_correct(content, tgt_answer))
    return rewards


def reward_has_words(prompts, completions, **kwargs):
    return [
        1.0 if has_words(c[-1]["content"] if isinstance(c, list) else c["content"]) else 0.0
        for c in completions
    ]


def fmt_time(seconds):
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    accuracy: float
    score: float
    num_correct: int
    completions: list
    total_tokens: int


def evaluate_model_hf(model, tokenizer, dataset, label="eval",
                      max_tokens=256, print_fn=print, device="cuda",
                      temperature=0.0, num_samples=1):
    """Evaluate with HF generate. Supports rejection sampling via num_samples > 1."""
    prompt_texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in dataset["prompt"]
    ]

    all_completions = []
    total_tokens = 0
    batch_size = 16 if num_samples == 1 else 4

    model.eval()
    with torch.no_grad():
        for i in range(0, len(prompt_texts), batch_size):
            batch_prompts = prompt_texts[i:i + batch_size]
            inputs = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            input_len = inputs["input_ids"].shape[1]

            if num_samples > 1 and temperature > 0:
                # Rejection sampling: generate N completions, pick by majority vote
                batch_answers_list = []
                for _ in range(num_samples):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=0.95,
                    )
                    sample_completions = []
                    for output in outputs:
                        comp_ids = output[input_len:]
                        comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                        sample_completions.append(comp_text)
                    batch_answers_list.append(sample_completions)

                # Majority vote per prompt
                for j in range(len(batch_prompts)):
                    candidates = [batch_answers_list[s][j] for s in range(num_samples)]
                    # Extract last number from each candidate
                    extracted = []
                    for c in candidates:
                        matches = _ALL_NUMS_RE.findall(c)
                        if matches:
                            extracted.append((int(float(matches[-1])), c))

                    if extracted:
                        # Majority vote on the extracted number
                        from collections import Counter
                        votes = Counter(num for num, _ in extracted)
                        winner_num = votes.most_common(1)[0][0]
                        # Pick the first completion that gives the winner answer and has words
                        best = None
                        for num, comp in extracted:
                            if num == winner_num:
                                if has_words(comp):
                                    best = comp
                                    break
                                elif best is None:
                                    best = comp
                        all_completions.append(best)
                    else:
                        all_completions.append(candidates[0])
                    total_tokens += sum(len(tokenizer.encode(c)) for c in candidates) // num_samples
            else:
                # Greedy decoding
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
                for output in outputs:
                    comp_ids = output[input_len:]
                    comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    all_completions.append(comp_text)
                    total_tokens += len(comp_ids)

    answers = list(dataset["answer"])
    rewards = [is_correct(text, ans) for text, ans in zip(all_completions, answers)]
    scores = speedrun_score(all_completions, answers)

    num_correct = int(sum(rewards))
    accuracy = num_correct / len(rewards) * 100.0
    score = sum(scores) / len(scores) * 100.0

    print_fn(f"  {label}: {accuracy:.1f}% acc, {score:.1f}% score ({num_correct}/{len(rewards)})")

    return EvalResult(
        accuracy=accuracy, score=score, num_correct=num_correct,
        completions=all_completions, total_tokens=total_tokens,
    )


# ---------------------------------------------------------------------------
# Phase 1: Supervised Fine-Tuning
# ---------------------------------------------------------------------------

def run_sft(args):
    """Fine-tune Qwen on chain-of-thought arithmetic data."""
    print("=" * 60)
    print("  PHASE 1: Supervised Fine-Tuning")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and "T4" not in torch.cuda.get_device_name(0)

    # Enable TF32 for faster matmuls on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Load SFT data
    print(f"\nLoading SFT data from {args.data}...")
    with open(args.data) as f:
        raw_data = [json.loads(line) for line in f]
    print(f"  {len(raw_data)} samples loaded")

    # Load model and tokenizer
    model_name = args.base_model or "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16 if use_bf16 else torch.float32,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else None,
    )

    # Tokenize dataset
    def tokenize_chat(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        tokenized = tokenizer(text, truncation=True, max_length=256, padding=False)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    dataset = Dataset.from_list(raw_data)
    tokenized = dataset.map(tokenize_chat, remove_columns=dataset.column_names)

    # SFT training
    output_dir = os.path.join(args.output_dir, "sft_checkpoint")
    from trl import SFTTrainer, SFTConfig

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.sft_lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            bf16=use_bf16,
            logging_steps=100,
            save_strategy="epoch",
            report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
            run_name=f"open_sft_{datetime.now().strftime('%H%M%S')}",
            max_length=256,
            torch_compile=True,
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
        train_dataset=tokenized,
        processing_class=tokenizer,
    )

    print(f"\n=== SFT Training ({args.epochs} epochs) ===\n")
    t0 = time.time()
    trainer.train()
    sft_time = time.time() - t0
    print(f"\nSFT completed in {fmt_time(sft_time)}")

    # Save final model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"SFT model saved to {output_dir}")

    # Quick eval
    print("\n=== Post-SFT Evaluation ===")
    tokenizer.padding_side = "left"  # Required for batched generation
    val_dataset = Dataset.from_parquet("data/val.parquet")
    result = evaluate_model_hf(model.to(device), tokenizer, val_dataset,
                               label="Val (post-SFT)", device=device)
    print(f"  Val score: {result.score:.1f}%")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_dir


# ---------------------------------------------------------------------------
# Phase 2: GRPO Reinforcement Learning
# ---------------------------------------------------------------------------

def run_grpo(args):
    """Run GRPO on top of the SFT model."""
    print("=" * 60)
    print("  PHASE 2: GRPO Reinforcement Learning")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and "T4" not in torch.cuda.get_device_name(0)
    use_vllm = torch.cuda.is_available()

    model_path = args.model or os.path.join(args.output_dir, "sft_checkpoint")
    print(f"Loading SFT model from {model_path}")

    SEED = int(hashlib.sha256(b"open_track").hexdigest(), 16) % (2**32)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if use_bf16 else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    train_dataset = Dataset.from_parquet("data/train.parquet")
    val_dataset = Dataset.from_parquet("data/val.parquet")

    from trl import GRPOConfig, GRPOTrainer

    run_name = f"open_grpo_{datetime.now().strftime('%H%M%S')}"
    output_dir = os.path.join(args.output_dir, "grpo_run")
    best_ckpt_dir = os.path.join(output_dir, "best_checkpoint")

    config_kwargs = dict(
        output_dir=output_dir,
        run_name=run_name,
        logging_steps=10,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        seed=SEED,
        shuffle_dataset=False,

        temperature=0.9,
        top_p=0.95,
        max_completion_length=args.max_completion_length,

        per_device_train_batch_size=12,
        num_generations=8,
        gradient_accumulation_steps=2,
        num_iterations=1,

        beta=1e-5,
        loss_type="dapo",
        scale_rewards=False,
        reward_weights=[1.0, 1.0],

        eval_strategy="no",
        save_strategy="no",

        max_steps=args.steps,
        learning_rate=args.grpo_lr,
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.1,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        warmup_steps=20,

        bf16=use_bf16,
        torch_compile=False,
        gradient_checkpointing=False,
    )

    if use_vllm:
        config_kwargs.update(
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.3,
            steps_per_generation=2,
        )
    else:
        config_kwargs["use_vllm"] = False
        gen_batch = 12 * 2 * 2
        config_kwargs["generation_batch_size"] = gen_batch

    train_args = GRPOConfig(**config_kwargs)

    # Import eval callback from train.py
    from train import GreedyEvalCallback, CompactProgressCallback

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_correctness, reward_has_words],
        args=train_args,
        train_dataset=train_dataset,
    )

    trainer.pop_callback(ProgressCallback)
    trainer.add_callback(CompactProgressCallback())

    eval_callback = GreedyEvalCallback(
        tokenizer=tokenizer,
        val_dataset=val_dataset,
        eval_every=args.eval_every,
        md_every=100,
        best_ckpt_dir=best_ckpt_dir,
        logs_dir=output_dir,
        print_fn=print,
        use_vllm=use_vllm,
        device=device,
    )
    trainer.add_callback(eval_callback)
    eval_callback.trainer = trainer

    print(f"\n=== GRPO Training ({args.steps} steps) ===\n")
    t0 = time.time()
    trainer.train()
    grpo_time = time.time() - t0
    print(f"\nGRPO completed in {fmt_time(grpo_time)}")
    print(f"Best val score: {eval_callback.best_score:.1f}% at step {eval_callback.best_step}")

    # Cleanup
    if use_vllm and hasattr(trainer, 'vllm_generation'):
        try:
            del trainer.vllm_generation
        except Exception:
            pass
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(3)

    return best_ckpt_dir


# ---------------------------------------------------------------------------
# Phase 3: Evaluation (with optional rejection sampling)
# ---------------------------------------------------------------------------

def run_eval(args):
    """Evaluate the best checkpoint with optional rejection sampling."""
    print("=" * 60)
    print("  PHASE 3: Test Evaluation")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and "T4" not in torch.cuda.get_device_name(0)

    model_path = args.model or os.path.join(args.output_dir, "grpo_run", "best_checkpoint")
    print(f"Loading model from {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if use_bf16 else torch.float32,
    ).to(device)

    test_id = Dataset.from_parquet("data/test_id.parquet")
    test_ood = Dataset.from_parquet("data/test_ood.parquet")
    val = Dataset.from_parquet("data/val.parquet")

    n_samples = args.n_samples
    temp = 0.7 if n_samples > 1 else 0.0
    tag = f" (rejection sampling N={n_samples})" if n_samples > 1 else " (greedy)"
    print(f"\nEvaluating{tag}...")

    val_result = evaluate_model_hf(model, tokenizer, val, "Val", device=device,
                                   temperature=temp, num_samples=n_samples)
    tid_result = evaluate_model_hf(model, tokenizer, test_id, "Test ID", device=device,
                                   temperature=temp, num_samples=n_samples)
    tood_result = evaluate_model_hf(model, tokenizer, test_ood, "Test OOD", device=device,
                                    temperature=temp, num_samples=n_samples)

    test_score = (tid_result.score + tood_result.score) / 2.0
    raw_score = (tid_result.accuracy + tood_result.accuracy) / 2.0
    penalty = raw_score - test_score

    print(f"\n{'=' * 58}")
    print(f"   OPEN TRACK RESULT{tag}")
    print(f"{'-' * 58}")
    print(f"   Score:  {test_score:.1f}%")
    print(f"{'=' * 58}")
    print(f"   Test ID:   {tid_result.score:.1f}% (score)  {tid_result.accuracy:.1f}% (acc)")
    print(f"   Test OOD:  {tood_result.score:.1f}% (score)  {tood_result.accuracy:.1f}% (acc)")
    if penalty > 0:
        print(f"   Penalty:   -{penalty:.1f} pts")
    print(f"   Val:       {val_result.score:.1f}%")

    return test_score


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_full(args):
    """Run the complete SFT + GRPO + Eval pipeline."""
    print("=" * 60)
    print("  OPEN TRACK: Full Pipeline")
    print("=" * 60)

    # Phase 1: SFT
    sft_path = run_sft(args)
    args.model = sft_path

    # Phase 2: GRPO
    best_ckpt = run_grpo(args)
    args.model = best_ckpt

    # Phase 3: Evaluate
    # Greedy first
    args.n_samples = 1
    greedy_score = run_eval(args)

    # Rejection sampling
    for n in [8, 16, 32]:
        args.n_samples = n
        rs_score = run_eval(args)

    print(f"\n{'=' * 58}")
    print(f"   PIPELINE COMPLETE")
    print(f"{'=' * 58}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Open Track Pipeline")
    subparsers = parser.add_subparsers(dest="command")

    # Common args
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", default="runs/open")
    common.add_argument("--base-model", default=None)
    common.add_argument("--max-completion-length", type=int, default=128)

    # SFT
    sft_parser = subparsers.add_parser("sft", parents=[common])
    sft_parser.add_argument("--data", default="data/sft_train.jsonl")
    sft_parser.add_argument("--epochs", type=int, default=3)
    sft_parser.add_argument("--batch-size", type=int, default=32)
    sft_parser.add_argument("--grad-accum", type=int, default=1)
    sft_parser.add_argument("--sft-lr", type=float, default=2e-5)

    # GRPO
    grpo_parser = subparsers.add_parser("grpo", parents=[common])
    grpo_parser.add_argument("--model", default=None)
    grpo_parser.add_argument("--steps", type=int, default=500)
    grpo_parser.add_argument("--grpo-lr", type=float, default=5e-6)
    grpo_parser.add_argument("--eval-every", type=int, default=25)

    # Eval
    eval_parser = subparsers.add_parser("eval", parents=[common])
    eval_parser.add_argument("--model", default=None)
    eval_parser.add_argument("--n-samples", type=int, default=1)

    # Full pipeline
    full_parser = subparsers.add_parser("full", parents=[common])
    full_parser.add_argument("--data", default="data/sft_train.jsonl")
    full_parser.add_argument("--epochs", type=int, default=3)
    full_parser.add_argument("--batch-size", type=int, default=32)
    full_parser.add_argument("--grad-accum", type=int, default=1)
    full_parser.add_argument("--sft-lr", type=float, default=2e-5)
    full_parser.add_argument("--steps", type=int, default=500)
    full_parser.add_argument("--grpo-lr", type=float, default=5e-6)
    full_parser.add_argument("--eval-every", type=int, default=25)
    full_parser.add_argument("--n-samples", type=int, default=1)
    full_parser.add_argument("--model", default=None)

    args = parser.parse_args()

    if args.command == "sft":
        run_sft(args)
    elif args.command == "grpo":
        run_grpo(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "full":
        run_full(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
