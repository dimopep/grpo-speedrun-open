# GRPO Arithmetic Speedrun — Open Track

**88.8% test score** on the [RAG Pack Arithmetic GRPO Speedrun](https://www.ragpack.ai/products/communities/v2/rlforllms/challenge/ef79c954-d176-42a2-88bd-e8fbf5f91211) (previous record: 67.4%).

Trains Qwen 2.5 (0.5B) to solve basic arithmetic using a two-phase approach: supervised fine-tuning on chain-of-thought examples, followed by GRPO reinforcement learning.

## Results

| Phase | Val Score | Test Score | Penalty |
|-------|-----------|------------|---------|
| Post-SFT | 90.5% | — | — |
| Post-GRPO (val peak) | 95.0% | — | — |
| **Test (greedy)** | — | **88.8%** | **0.0** |

- Test ID: 87.8% | Test OOD: 89.8%
- Zero natural language penalty
- SFT training time: ~13 min on RTX 5090 (down from 58 min on A5000)
- Total cost: ~$0.46

## Approach

### Phase 1: SFT Data Generation

Generate 50K arithmetic problems with step-by-step solutions using Python. Answers are computed programmatically — correct by construction.

```
Q: How much is 3899 plus 9094?
A: Let me add these numbers together.

   3899 + 9094 = 12993

   The answer is 12993.
```

Covers all 4 operations (+, -, *, /) across 4 difficulty levels, matching the competition dataset distribution.

### Phase 2: Supervised Fine-Tuning

Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` on the SFT data for 3 epochs. This teaches the model arithmetic reasoning patterns — how to approach each operation step by step.

Optimized for RTX 5090: Flash Attention 2, TF32 matmuls, torch.compile, batch size 32, 4 dataloader workers.

Post-SFT validation: **90.5%**

### Phase 3: GRPO Reinforcement Learning

Run GRPOTrainer (from the `trl` library) on top of the SFT checkpoint for 500 steps. The RL phase refines the model's existing arithmetic ability using reward signals for correctness and natural language usage.

Key GRPO config:
- `reward_weights=[1.0, 1.0]` — equal weight for correctness and natural language
- `learning_rate=5e-6`
- `max_completion_length=128`
- `temperature=0.9`

Validation peaked at **95.0%** at step 100.

### Phase 4: Evaluation

Greedy decoding on test sets. Also tested rejection sampling (majority vote with N=16) which gave marginal improvement (+0.1%).

## Quick Start

### 1. Generate SFT Data

```bash
python generate_sft_data.py --n 50000 --output data/sft_train.jsonl
```

### 2. Run Full Pipeline (GPU required)

```bash
# Set your WandB key (optional but recommended)
export WANDB_API_KEY="your_key_here"

# Run SFT + GRPO + Evaluation
python open_track.py full \
    --data data/sft_train.jsonl \
    --epochs 3 \
    --steps 500 \
    --max-completion-length 128
```

Or run each phase separately:

```bash
# Phase 1: SFT
python open_track.py sft --data data/sft_train.jsonl --epochs 3

# Phase 2: GRPO
python open_track.py grpo --model runs/open/sft_checkpoint --steps 500

# Phase 3: Evaluate
python open_track.py eval --model runs/open/grpo_run/best_checkpoint
python open_track.py eval --model runs/open/grpo_run/best_checkpoint --n-samples 16
```

### 3. Main Track Only (hyperparameter tuning)

```bash
# Quick local test (40 steps)
python train.py --quick --lr 7e-6 --reward-words-weight 0.75

# Full run
python train.py --lr 7e-6 --reward-words-weight 1.0 \
    --max-completion-length 56 --warmup-steps 15 --max-steps 160

# Hyperparameter sweep
python sweep.py --tier 1 --steps 40
```

## Requirements

```
torch
transformers
trl
datasets
accelerate
flash-attn       # CUDA only — significant speedup for attention
vllm             # CUDA only — omit for Apple Silicon
wandb            # optional, for experiment tracking
tabulate
huggingface_hub
```

Install:
```bash
pip install torch transformers trl datasets accelerate wandb tabulate huggingface_hub
pip install flash-attn  # CUDA only, requires build tools
pip install vllm  # only on CUDA machines
```

The dataset is auto-downloaded from HuggingFace on first run (`ChrisMcCormick/basic-arithmetic`).

## File Structure

```
generate_sft_data.py   — Generate SFT training data (chain-of-thought arithmetic)
open_track.py          — Open Track pipeline: SFT + GRPO + evaluation
train.py               — Main Track training script with CLI args
sweep.py               — Hyperparameter sweep runner
```

## Key Findings

1. **SFT before RL is transformative.** Teaching reasoning patterns first, then refining with RL, beats RL-only training by 13+ points (88.8% vs 75.2%).

2. **Reward design matters.** Equal weighting for correctness and natural language (`reward_weights=[1.0, 1.0]`) eliminates the word penalty entirely.

3. **Completion length is a hidden lever.** Too short and the model can't express reasoning. Too long and training is slow. The optimal length depends on the generation backend (vLLM vs HF generate).

4. **vLLM generates shorter completions than HF generate.** The same config produces different completion lengths (17-18 vs 25-30 tokens) depending on the backend, which significantly affects word penalty scores.

## Hardware

Developed and tested on:
- Apple Silicon MacBook (local experiments, MPS backend)
- RunPod RTX 5090 32GB (GPU training with Flash Attention 2)
- RunPod RTX A5000 24GB (previous GPU experiments with vLLM)
- Google Colab T4 (Main Track submissions)

## Acknowledgments

- [RAG Pack RL for LLMs Course](https://www.ragpack.ai/) by Jay Alammar et al.
- Built with [Claude Code](https://claude.ai/claude-code) (Opus 4.6)
