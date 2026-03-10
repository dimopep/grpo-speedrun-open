#!/usr/bin/env python3
"""
Hyperparameter sweep runner for the GRPO Speedrun.

Runs abbreviated local experiments (40-80 steps) and compares validation scores.
Results are saved to runs/sweep_results.csv.

Usage:
    python sweep.py                    # Run all Tier 1 experiments
    python sweep.py --tier 2           # Run Tier 2 experiments
    python sweep.py --experiment lr    # Run only the LR sweep
"""

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime

PYTHON = os.path.join(os.path.dirname(__file__), ".venv", "bin", "python")
TRAIN_SCRIPT = os.path.join(os.path.dirname(__file__), "train.py")


def run_experiment(name, extra_args, steps=40):
    """Run a single training experiment and return the score from stdout."""
    cmd = [
        PYTHON, TRAIN_SCRIPT,
        "--name", name,
        "--max-steps", str(steps),
        "--eval-every", "10",
    ] + extra_args

    print(f"\n{'=' * 60}")
    print(f"  Experiment: {name}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'=' * 60}\n")

    result = subprocess.run(cmd, capture_output=False, text=True)
    return result.returncode


# ---------------------------------------------------------------------------
# Experiment Definitions
# ---------------------------------------------------------------------------

TIER_1 = {
    "baseline_v04": [],
    "lr_7e-6": ["--lr", "7e-6"],
    "lr_8e-6": ["--lr", "8e-6"],
    "lr_1e-5": ["--lr", "1e-5"],
    "gen12_batch12": ["--num-generations", "12", "--batch-size", "12", "--grad-accum", "2", "--steps-per-gen", "2"],
    "reward_075": ["--reward-words-weight", "0.75"],
    "prompt_div_4": ["--batch-size", "16", "--num-generations", "8", "--grad-accum", "2", "--steps-per-gen", "2"],
}

# Tier 2 builds on the best combo config: lr=7e-6, reward_words=0.75
_COMBO_BASE = ["--lr", "7e-6", "--reward-words-weight", "0.75"]

TIER_2 = {
    "combo_baseline": _COMBO_BASE,
    "combo_temp_07": _COMBO_BASE + ["--temperature", "0.7", "--top-p", "0.85"],
    "combo_temp_06": _COMBO_BASE + ["--temperature", "0.6", "--top-p", "0.8"],
    "combo_num_iter_2": _COMBO_BASE + ["--num-iterations", "2"],
    "combo_completion_40": _COMBO_BASE + ["--max-completion-length", "40"],
    "combo_completion_32": _COMBO_BASE + ["--max-completion-length", "32"],
    "combo_beta_0": _COMBO_BASE + ["--beta", "0.0"],
    "combo_wd_005": _COMBO_BASE + ["--weight-decay", "0.05"],
    "combo_wd_02": _COMBO_BASE + ["--weight-decay", "0.2"],
    "combo_warmup_15": _COMBO_BASE + ["--warmup-steps", "15"],
}

TIER_3_SEEDS = {
    f"seed_{phrase.replace(' ', '_')}": _COMBO_BASE + ["--seed", phrase]
    for phrase in [
        "RAG Pack", "hello world", "GRPO speed", "arithmetic",
        "fast learner", "reward signal", "token magic",
        "gradient flow", "qwen master", "batch norm",
    ]
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--experiment", type=str, default=None, help="Run a specific experiment by name")
    parser.add_argument("--steps", type=int, default=40, help="Steps per experiment (default: 40)")
    args = parser.parse_args()

    experiments = {1: TIER_1, 2: TIER_2, 3: TIER_3_SEEDS}[args.tier]

    if args.experiment:
        if args.experiment in experiments:
            experiments = {args.experiment: experiments[args.experiment]}
        else:
            print(f"Unknown experiment: {args.experiment}")
            print(f"Available: {list(experiments.keys())}")
            sys.exit(1)

    results_file = os.path.join("runs", "sweep_results.csv")
    os.makedirs("runs", exist_ok=True)

    file_exists = os.path.exists(results_file)
    with open(results_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "experiment", "tier", "steps", "return_code"])

        for name, extra_args in experiments.items():
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            rc = run_experiment(name, extra_args, steps=args.steps)
            writer.writerow([ts, name, args.tier, args.steps, rc])
            f.flush()
            print(f"\n  >> {name}: return_code={rc}")

    print(f"\nSweep complete. Results logged to {results_file}")


if __name__ == "__main__":
    main()
