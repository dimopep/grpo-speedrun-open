#!/usr/bin/env python3
"""
Arithmetic GRPO Speedrun — Local Apple Silicon Training Script

Extracted from the Colab notebook (rules.txt) with modifications for local
development on MPS (no vLLM, bf16 enabled).

Usage:
    python train.py                          # Run with default v0.4 config
    python train.py --lr 8e-6 --steps 120    # Override hyperparameters
    python train.py --quick                  # Quick 40-step test run

For Colab T4 submission, use the original notebook with use_vllm=True and bf16=False.
"""

import argparse
import gc
import hashlib
import os
import re
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

# Enable offline mode if the model is already cached, to avoid proxy issues.
# Must be set BEFORE importing huggingface_hub/transformers.
_hf_cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                             "models--Qwen--Qwen2.5-0.5B-Instruct")
if os.path.isdir(_hf_cache_dir):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_callback import ProgressCallback, TrainerCallback

import datasets as hf_datasets

hf_datasets.disable_progress_bar()
warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")

# ---------------------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="GRPO Speedrun — Local Training")

    # Experiment name
    p.add_argument("--name", type=str, default=None, help="Run name suffix")
    p.add_argument("--seed", type=str, default="RAG Pack", help="Seed phrase")

    # Tier 1 hyperparameters
    p.add_argument("--lr", type=float, default=6e-6, help="Learning rate")
    p.add_argument("--num-generations", type=int, default=8, help="GRPO group size")
    p.add_argument("--batch-size", type=int, default=12, help="Per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    p.add_argument("--steps-per-gen", type=int, default=2, help="Steps per generation")
    p.add_argument("--reward-words-weight", type=float, default=0.5, help="Weight for has_words reward")

    # Tier 2 hyperparameters
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-steps", type=int, default=160)
    p.add_argument("--max-completion-length", type=int, default=48)
    p.add_argument("--num-iterations", type=int, default=1)
    p.add_argument("--beta", type=float, default=1e-5, help="KL penalty coefficient")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=10)

    # Evaluation
    p.add_argument("--eval-every", type=int, default=20)

    # Shortcuts
    p.add_argument("--quick", action="store_true", help="Quick 40-step test run")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def fmt_time(seconds):
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


@contextmanager
def suppress_output():
    with open(os.devnull, "w") as devnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


# ---------------------------------------------------------------------------
# Device Detection
# ---------------------------------------------------------------------------

def get_device_info():
    """Detect available device and return (device_str, use_bf16, use_vllm)."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        is_t4 = "T4" in gpu_name
        # T4 doesn't support bf16 well (use fp16/fp32); all CUDA GPUs can use vLLM
        return "cuda", not is_t4, True
    elif torch.backends.mps.is_available():
        return "mps", True, False  # Apple Silicon: bf16 yes, vLLM no
    else:
        return "cpu", False, False


# ---------------------------------------------------------------------------
# Reward Functions
# ---------------------------------------------------------------------------

_ALL_NUMS_RE = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def is_correct(completion, answer):
    matches = _ALL_NUMS_RE.findall(completion)
    if not matches:
        return 0.0
    last_number = int(float(matches[-1]))
    return 1.0 if last_number == answer else 0.0


def has_words(text):
    return bool(_WORD_RE.search(text))


def reward_correctness(prompts, completions, answer, **kwargs):
    rewards = []
    for completion_msg, tgt_answer in zip(completions, answer):
        content = completion_msg[-1]["content"] if isinstance(completion_msg, list) else completion_msg["content"]
        reward = is_correct(content, tgt_answer)
        rewards.append(reward)
    return rewards


def reward_has_words(prompts, completions, **kwargs):
    return [
        1.0 if has_words(c[-1]["content"] if isinstance(c, list) else c["content"]) else 0.0
        for c in completions
    ]


def speedrun_score(completions, answers):
    scores = []
    for text, tgt in zip(completions, answers):
        if is_correct(text, tgt) == 0.0:
            scores.append(0.0)
        else:
            scores.append(1.0 if has_words(text) else 0.5)
    return scores


# ---------------------------------------------------------------------------
# Evaluation (HuggingFace generate — no vLLM needed)
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    accuracy: float
    score: float
    num_correct: int
    completions: list
    total_tokens: int


def evaluate_model_hf(model, tokenizer, dataset, label="eval",
                      max_tokens=256, print_fn=print, device="mps"):
    """Run greedy decoding via HF model.generate() and return an EvalResult."""
    prompt_texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in dataset["prompt"]
    ]

    all_completions = []
    total_tokens = 0
    batch_size = 16

    model.eval()
    with torch.no_grad():
        for i in range(0, len(prompt_texts), batch_size):
            batch_prompts = prompt_texts[i : i + batch_size]
            inputs = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            input_len = inputs["input_ids"].shape[1]

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,  # greedy
                temperature=None,
                top_p=None,
            )

            for j, output in enumerate(outputs):
                completion_ids = output[input_len:]
                completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
                all_completions.append(completion_text)
                total_tokens += len(completion_ids)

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
# Callbacks
# ---------------------------------------------------------------------------

class GreedyEvalCallback(TrainerCallback):
    """Periodically runs greedy decoding on the validation set, saves the best
    checkpoint by speedrun score, and optionally writes a validation markdown file.
    Supports both vLLM (CUDA) and HF generate (MPS/CPU) modes.
    """

    def __init__(self, tokenizer, val_dataset, eval_every=20, md_every=100,
                 best_ckpt_dir="best_checkpoint", logs_dir="logs",
                 print_fn=print, use_vllm=False, device="mps"):
        self.tokenizer = tokenizer
        self.val_dataset = val_dataset
        self.eval_every = eval_every
        self.md_every = md_every
        self.best_ckpt_dir = best_ckpt_dir
        self.logs_dir = logs_dir
        self.print_fn = print_fn
        self.use_vllm = use_vllm
        self.device = device
        self.best_score = -1.0
        self.best_step = -1
        self.total_eval_time = 0.0
        self.best_wall_time = None
        self.best_eval_time = None

    def _run_eval(self, model, state):
        if not state.is_world_process_zero:
            return

        step = state.global_step

        t0 = time.time()

        if self.use_vllm:
            from vllm import SamplingParams

            llm = self.trainer.vllm_generation.llm
            llm.wake_up(tags=["weights", "kv_cache"])

            prompt_texts = [
                self.tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                for p in self.val_dataset["prompt"]
            ]
            params = SamplingParams(temperature=0, max_tokens=256)
            outputs = llm.generate(prompt_texts, params, use_tqdm=False)
            all_completions = [o.outputs[0].text for o in outputs]
            total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

            answers = list(self.val_dataset["answer"])
            rewards = [is_correct(text, ans) for text, ans in zip(all_completions, answers)]
            scores = speedrun_score(all_completions, answers)
            num_correct = int(sum(rewards))
            accuracy = num_correct / len(rewards) * 100.0
            score = sum(scores) / len(scores) * 100.0

            result = EvalResult(
                accuracy=accuracy, score=score, num_correct=num_correct,
                completions=all_completions, total_tokens=total_tokens,
            )
        else:
            # HF generate path — get the unwrapped model
            unwrapped = model.module if hasattr(model, "module") else model
            result = evaluate_model_hf(
                unwrapped, self.tokenizer, self.val_dataset,
                label=f"val@step{step}",
                print_fn=lambda *a, **kw: None,
                device=self.device,
            )

        elapsed = time.time() - t0
        self.total_eval_time += elapsed

        total = len(result.completions)
        mean_len = result.total_tokens / total if total else 0.0

        is_best = result.score > self.best_score

        if is_best:
            self.best_score = result.score
            self.best_step = step
            self.best_wall_time = t0
            self.best_eval_time = self.total_eval_time - elapsed
            _m = model.module if hasattr(model, "module") else model
            _m.save_pretrained(self.best_ckpt_dir)
            self.tokenizer.save_pretrained(self.best_ckpt_dir)

        best_tag = " ★" if is_best else f" (best {self.best_score:.1f}% @ step {self.best_step})"
        self.print_fn(
            f"  Validation {result.score:5.1f}% ({result.num_correct}/{total} correct)  {elapsed:.1f}s, len {mean_len:.0f}{best_tag}"
        )

        try:
            import wandb
            if wandb.run:
                wandb.log({
                    "eval/val_score": result.score,
                    "eval/val_accuracy": result.accuracy,
                    "eval/runtime": elapsed,
                    "eval/mean_length": mean_len,
                }, commit=False)
        except ImportError:
            pass

        if (step == 0) or is_best or (self.md_every and step % self.md_every == 0):
            self._write_val_markdown(result, step)

        if self.use_vllm:
            llm.sleep(level=2)

    _OP_SHORT = {"+": "Add", "-": "Sub", "*": "Mult", "/": "Div"}
    _DIFF_SHORT = {
        "easy": "Easy", "medium_easy": "Med-Easy",
        "medium_hard": "Med-Hard", "hard": "Hard",
    }

    def _write_val_markdown(self, result, step):
        path = os.path.join(self.logs_dir, f"step{step}_val.md")
        answers = list(self.val_dataset["answer"])
        questions = self.val_dataset["question"]
        ops = self.val_dataset["op"]
        diffs = self.val_dataset["difficulty"]

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Validation @ Step {step}\n\n")
            f.write(f"Accuracy: {result.accuracy:.1f}% | Score: {result.score:.1f}%\n\n---\n\n")
            for i, (comp, ans) in enumerate(zip(result.completions, answers)):
                correct = is_correct(comp, ans) > 0
                words = has_words(comp)
                op_label = self._OP_SHORT.get(ops[i], ops[i])
                diff_label = self._DIFF_SHORT.get(diffs[i], diffs[i])

                if correct and words:
                    tag = "PASS"
                elif correct:
                    tag = "PASS (no words)"
                else:
                    matches = _ALL_NUMS_RE.findall(comp)
                    model_ans = int(float(matches[-1])) if matches else "?"
                    tag = f"FAIL (Answered: {model_ans})"

                f.write(f"**Q{i+1} - {op_label} - {diff_label}** | {tag}\n")
                f.write(f"{questions[i]} (Correct Answer: {int(ans)})\n\n")
                f.write(f"{comp.strip()}\n\n")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._run_eval(model, state)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_every == 0:
            self._run_eval(model, state)


class CompactProgressCallback(ProgressCallback):
    _TRAIN_KEYS = [
        ("reward", "reward", "{:.3f}"),
        ("reward_std", "±", "{:.3f}"),
        ("completions/mean_length", "len", "{:.0f}"),
        ("kl", "kl", "{:.5f}"),
        ("entropy", "entropy", "{:.3f}"),
        ("completions/clipped_ratio", "clipped", "{:.1%}"),
        ("step_time", "s/step", "{:.2f}"),
    ]

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or self.training_bar is None:
            return
        if "reward" not in logs:
            return
        parts = [f"  Step {state.global_step:>5d}"]
        for key, label, fmt in self._TRAIN_KEYS:
            val = logs.get(key)
            if val is None:
                continue
            parts.append(f"{label} {fmt.format(val)}")
        self.training_bar.write(" | ".join(parts))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.quick:
        args.max_steps = 40
        args.eval_every = 10

    # Device setup
    device_str, use_bf16, use_vllm = get_device_info()
    print(f"Device: {device_str}, bf16: {use_bf16}, vLLM: {use_vllm}")

    # Seed
    SEED = int(hashlib.sha256(args.seed.encode()).hexdigest(), 16) % (2**32)
    print(f"Seed: `{args.seed}` -> {SEED}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Run name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name_suffix = args.name or f"lr{args.lr}_g{args.num_generations}_s{args.max_steps}"
    RUN_NAME = f"{timestamp} - {name_suffix}"

    run_dir = os.path.join("runs", RUN_NAME)
    os.makedirs(run_dir, exist_ok=True)

    LOG_FILE = os.path.join(run_dir, "run.log")
    _log_file_handle = open(LOG_FILE, "a")

    def print0(*a, **kw):
        print(*a, **kw)
        kw.pop("file", None)
        kw.pop("flush", None)
        print(*a, file=_log_file_handle, flush=True, **kw)

    print0(f"Run: {RUN_NAME}")
    print0(f"Log: {LOG_FILE}")

    # ── WandB ──
    try:
        import wandb
        os.environ["WANDB_PROJECT"] = "grpo-speedrun"
        api_key = os.environ.get("WANDB_API_KEY", None)
        if api_key:
            wandb.login(key=api_key)
        else:
            print0("WANDB_API_KEY not set — disabling wandb.")
            os.environ["WANDB_MODE"] = "disabled"
    except ImportError:
        os.environ["WANDB_MODE"] = "disabled"

    # ── Dataset ──
    data_dir = "data"
    required_files = ["train.parquet", "val.parquet", "test_id.parquet", "test_ood.parquet"]
    has_data = all(os.path.exists(os.path.join(data_dir, f)) for f in required_files)

    if not has_data:
        print0("Downloading dataset...")
        from huggingface_hub import snapshot_download
        os.makedirs(data_dir, exist_ok=True)
        try:
            snapshot_download(
                repo_id="ChrisMcCormick/basic-arithmetic",
                repo_type="dataset",
                local_dir=data_dir,
            )
        except Exception as e:
            missing = [f for f in required_files if not os.path.exists(os.path.join(data_dir, f))]
            if missing:
                print0(f"\nERROR: Cannot download dataset ({type(e).__name__}: {e})")
                print0(f"Missing files in data/: {missing}")
                print0(f"\nTo fix, manually download the dataset:")
                print0(f"  1. Visit: https://huggingface.co/datasets/ChrisMcCormick/basic-arithmetic")
                print0(f"  2. Download parquet files to: {os.path.abspath(data_dir)}/")
                print0(f"  Or run on a network without proxy restrictions.")
                sys.exit(1)

    train_dataset = Dataset.from_parquet(os.path.join(data_dir, "train.parquet"))
    val_dataset = Dataset.from_parquet(os.path.join(data_dir, "val.parquet"))
    test_id_dataset = Dataset.from_parquet(os.path.join(data_dir, "test_id.parquet"))
    test_ood_dataset = Dataset.from_parquet(os.path.join(data_dir, "test_ood.parquet"))

    print0(f"\n======== Dataset Sizes ========")
    print0(f"train:    {len(train_dataset)}")
    print0(f"val:      {len(val_dataset)}")
    print0(f"test_id:  {len(test_id_dataset)}")
    print0(f"test_ood: {len(test_ood_dataset)}\n")

    # ── GRPOConfig ──
    from trl import GRPOConfig, GRPOTrainer

    config_kwargs = dict(
        # Logging
        output_dir="qwen-grpo",
        run_name=RUN_NAME,
        logging_steps=10,
        report_to="wandb",
        seed=SEED,

        shuffle_dataset=False,

        # GRPO & Rollouts
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_length=args.max_completion_length,

        per_device_train_batch_size=args.batch_size,
        num_generations=args.num_generations,
        gradient_accumulation_steps=args.grad_accum,
        num_iterations=args.num_iterations,

        beta=args.beta,
        loss_type="dapo",
        scale_rewards=False,
        reward_weights=[1.0, args.reward_words_weight],

        # Evaluation & Checkpointing
        eval_strategy="no",
        save_strategy="no",

        # Optimizer
        max_steps=args.max_steps,
        learning_rate=args.lr,
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup_steps,

        # Performance
        bf16=use_bf16,
        torch_compile=False,
        gradient_checkpointing=False,
    )

    if use_vllm:
        config_kwargs.update(
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.3,
            steps_per_generation=args.steps_per_gen,
        )
    else:
        config_kwargs["use_vllm"] = False
        # Without vLLM, steps_per_generation is replaced by generation_batch_size
        # generation_batch_size = batch * grad_accum * steps_per_gen (equivalent)
        gen_batch = args.batch_size * args.grad_accum * args.steps_per_gen
        # Must be divisible by num_generations
        gen_batch = max(gen_batch, args.num_generations)
        remainder = gen_batch % args.num_generations
        if remainder != 0:
            gen_batch += args.num_generations - remainder
        config_kwargs["generation_batch_size"] = gen_batch

    train_args = GRPOConfig(**config_kwargs)

    # ── Review Config ──
    import tabulate

    _prompt_batch = train_args.per_device_train_batch_size * train_args.gradient_accumulation_steps // train_args.num_generations
    _eff_batch = train_args.per_device_train_batch_size * train_args.gradient_accumulation_steps

    rows = [
        ["Prompt Batch Size", _prompt_batch, "Unique prompts per training step"],
        ["Group Size", train_args.num_generations, "Responses per prompt"],
        ["Effective Batch Size", _eff_batch, "Total sequences per optimizer step"],
    ]
    print0(tabulate.tabulate(rows, headers=["Item", "Value", "Description"], tablefmt="github"))

    rows = [
        ["Learning Rate", train_args.learning_rate],
        ["Warmup Steps", train_args.warmup_steps],
        ["Training Steps", train_args.max_steps],
        ["Max Length", train_args.max_completion_length],
        ["Temperature", train_args.temperature],
        ["Top P", train_args.top_p],
        ["KL Beta", train_args.beta],
        ["Reward Weights", train_args.reward_weights],
        ["Num Iterations", train_args.num_iterations],
    ]
    print0(tabulate.tabulate(rows, headers=["Item", "Value"], tablefmt="github"))
    print0("")

    # ── Model ──
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print0(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16 if use_bf16 else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # ── Trainer ──
    print0(f"\n=== Training ===\n")

    if use_vllm:
        with suppress_output():
            trainer = GRPOTrainer(
                model=model,
                reward_funcs=[reward_correctness, reward_has_words],
                args=train_args,
                train_dataset=train_dataset,
            )
    else:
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
        best_ckpt_dir=os.path.join(run_dir, "best_checkpoint"),
        logs_dir=run_dir,
        print_fn=print0,
        use_vllm=use_vllm,
        device=device_str,
    )

    trainer.add_callback(eval_callback)
    eval_callback.trainer = trainer

    # ── Train ──
    t0 = time.time()
    trainer.train()
    wall_time = time.time() - t0

    # ── Training Summary ──
    print0(f"\n=== Training Summary ===")
    if torch.cuda.is_available():
        print0(f"  Peak memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    eval_time = eval_callback.total_eval_time
    train_time = wall_time - eval_time

    if eval_callback.best_wall_time is not None:
        train_time_at_best = (eval_callback.best_wall_time - t0) - eval_callback.best_eval_time
    else:
        train_time_at_best = train_time

    print0(f"  Overall training loop: {fmt_time(wall_time)}")
    print0(f"      Validation passes: {fmt_time(eval_time)}")
    print0(f"    Time to best chkpnt: {fmt_time(train_time_at_best)}  (step {eval_callback.best_step})")

    # ── Test Evaluation ──
    final_ckpt = os.path.join(run_dir, "final_checkpoint")
    trainer.save_model(final_ckpt)
    print0(f"\n  Saved final model to {final_ckpt}")

    # Shut down vLLM engine before loading test model
    if use_vllm and hasattr(trainer, 'vllm_generation'):
        try:
            trainer.vllm_generation.llm.wake_up(tags=["weights", "kv_cache"])
        except Exception:
            pass
        try:
            del trainer.vllm_generation
        except Exception:
            pass

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import time as _time
    _time.sleep(3)  # Give GPU memory time to release

    best_ckpt = os.path.join(run_dir, "best_checkpoint")
    print0(f"\n  Loading BEST checkpoint (step {eval_callback.best_step}) for test evaluation...")

    # Always use HF generate for test evaluation to avoid vLLM reload issues
    best_model = AutoModelForCausalLM.from_pretrained(
        best_ckpt, dtype=torch.bfloat16 if use_bf16 else torch.float32,
    ).to(device_str)

    print0(f"\n=== Test Evaluation (timed) ===")
    t_test = time.time()

    tid_result = evaluate_model_hf(
        best_model, tokenizer, test_id_dataset, "Test ID",
        print_fn=print0, device=device_str,
    )
    tood_result = evaluate_model_hf(
        best_model, tokenizer, test_ood_dataset, "Test OOD",
        print_fn=print0, device=device_str,
    )
    test_eval_time = time.time() - t_test
    del best_model

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── Final Scores ──
    test_score = (tid_result.score + tood_result.score) / 2.0
    raw_test_score = (tid_result.accuracy + tood_result.accuracy) / 2.0
    penalty_impact = raw_test_score - test_score
    speedrun_time = train_time_at_best + test_eval_time

    try:
        import wandb
        if wandb.run:
            wandb.log({
                "speedrun/score": test_score,
                "speedrun/time": round(speedrun_time / 60.0, 2),
                "speedrun/penalty_points_lost": round(penalty_impact, 2),
                "speedrun/best_step": eval_callback.best_step,
            })
            wandb.summary["seed_phrase"] = args.seed
            wandb.save(LOG_FILE)
            wandb.finish()
    except Exception:
        pass

    W = 58
    print0(f"\n{'=' * W}")
    print0(f"   SPEEDRUN RESULT")
    print0(f"{'-' * W}")
    print0(f"")
    print0(f"   Score:  {test_score:.1f}%")
    print0(f"    Time:  {fmt_time(speedrun_time)}")
    print0(f"")
    print0(f"{'=' * W}")
    print0(f"\n   Score Breakdown")
    print0(f"   {'-' * 18}")
    print0(f"   Test ID:          {tid_result.score:.1f}%  (score)    {tid_result.accuracy:.1f}%  (acc)")
    print0(f"   Test OOD:         {tood_result.score:.1f}%  (score)    {tood_result.accuracy:.1f}%  (acc)")
    if penalty_impact > 0:
        print0(f"   No-word penalty:  -{penalty_impact:.1f} pts")
    print0(f"")
    print0(f"   Timing Breakdown")
    print0(f"   {'-' * 18}")
    print0(f"   Best Checkpoint Step:    {eval_callback.best_step} / {train_args.max_steps}")
    print0(f"   Best Checkpoint Time:    {fmt_time(train_time_at_best)}")
    print0(f"   Test evaluation:         {fmt_time(test_eval_time)}")

    _log_file_handle.close()

    return test_score


if __name__ == "__main__":
    main()
