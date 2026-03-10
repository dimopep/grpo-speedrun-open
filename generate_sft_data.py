#!/usr/bin/env python3
"""
Generate a large SFT dataset for arithmetic chain-of-thought training.

Creates problems matching the competition distribution with step-by-step
natural language solutions. The model will learn to reason before answering.

Output: data/sft_train.jsonl (chat format, ready for SFT)
"""

import json
import os
import random
from pathlib import Path

random.seed(42)

# ---------------------------------------------------------------------------
# Problem generators by operation and difficulty
# ---------------------------------------------------------------------------

DIFFICULTY_RANGES = {
    "easy":        (1, 99),
    "medium_easy": (10, 9999),
    "medium_hard": (100, 9999),
    "hard":        (1000, 9999),
}

# Match competition distribution: 40% med_easy, 40% med_hard, 10% easy, 10% hard
DIFFICULTY_WEIGHTS = {
    "easy": 0.10,
    "medium_easy": 0.40,
    "medium_hard": 0.40,
    "hard": 0.10,
}


def generate_numbers(difficulty, op):
    """Generate appropriate numbers for given difficulty and operation."""
    lo, hi = DIFFICULTY_RANGES[difficulty]

    if op == "+":
        a = random.randint(lo, hi)
        b = random.randint(lo, hi)
    elif op == "-":
        a = random.randint(lo, hi)
        b = random.randint(lo, hi)
    elif op == "*":
        if difficulty == "hard":
            a = random.randint(100, 9999)
            b = random.randint(100, 9999)
        elif difficulty == "medium_hard":
            a = random.randint(10, 999)
            b = random.randint(10, 999)
        elif difficulty == "medium_easy":
            a = random.randint(10, 999)
            b = random.randint(1, 99)
        else:
            a = random.randint(1, 99)
            b = random.randint(1, 99)
    elif op == "/":
        # Generate division that results in an integer
        if difficulty in ("hard", "medium_hard"):
            b = random.randint(2, 999)
            result = random.randint(1, 999)
        elif difficulty == "medium_easy":
            b = random.randint(2, 99)
            result = random.randint(1, 99)
        else:
            b = random.randint(2, 20)
            result = random.randint(1, 20)
        a = b * result

    return a, b


def compute_answer(a, b, op):
    """Compute the correct answer."""
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        return a // b


# ---------------------------------------------------------------------------
# Question phrasing templates (variety for robust training)
# ---------------------------------------------------------------------------

QUESTION_TEMPLATES = {
    "+": [
        "What is {a} + {b}?",
        "Calculate {a} plus {b}.",
        "How much is {a} + {b}?",
        "What's the sum of {a} and {b}?",
        "Add {a} and {b}.",
        "How much is {a} plus {b}?",
        "Find the result of {a} + {b}.",
        "{a} + {b} = ?",
        "What do you get when you add {a} to {b}?",
        "Compute {a} + {b}.",
    ],
    "-": [
        "What is {a} - {b}?",
        "Calculate {a} minus {b}.",
        "How much is {a} - {b}?",
        "What's the difference between {a} and {b}?",
        "Subtract {b} from {a}.",
        "How much is {a} minus {b}?",
        "Find the result of {a} - {b}.",
        "{a} - {b} = ?",
        "What do you get when you subtract {b} from {a}?",
        "Compute {a} - {b}.",
    ],
    "*": [
        "What is {a} × {b}?",
        "Calculate {a} times {b}.",
        "How much is {a} * {b}?",
        "What's the product of {a} and {b}?",
        "Multiply {a} by {b}.",
        "How much is {a} multiplied by {b}?",
        "Find the result of {a} × {b}.",
        "{a} * {b} = ?",
        "What do you get when you multiply {a} by {b}?",
        "Compute {a} * {b}.",
    ],
    "/": [
        "What is {a} ÷ {b}?",
        "Calculate {a} divided by {b}.",
        "How much is {a} / {b}?",
        "What's {a} divided by {b}?",
        "Divide {a} by {b}.",
        "How much is {a} divided by {b}?",
        "Find the result of {a} ÷ {b}.",
        "{a} / {b} = ?",
        "What do you get when you divide {a} by {b}?",
        "Compute {a} / {b}.",
    ],
}


# ---------------------------------------------------------------------------
# Chain-of-thought response templates
# ---------------------------------------------------------------------------

def generate_cot_addition(a, b, answer):
    """Generate chain-of-thought for addition."""
    templates = [
        f"Let me add these numbers together.\n\n{a} + {b} = {answer}\n\nThe answer is {answer}.",
        f"To find {a} + {b}, I'll add them:\n\n{a} + {b} = {answer}\n\nSo the result is {answer}.",
        f"Adding {a} and {b}:\n\n{a} + {b} = {answer}\n\nThe answer is {answer}.",
        f"Let me calculate this addition.\n\n{a} + {b} = {answer}\n\nTherefore, the answer is {answer}.",
        f"I need to add {a} and {b} together.\n\n{a} + {b} = {answer}\n\nThe result is {answer}.",
    ]
    return random.choice(templates)


def generate_cot_subtraction(a, b, answer):
    """Generate chain-of-thought for subtraction."""
    templates = [
        f"Let me subtract {b} from {a}.\n\n{a} - {b} = {answer}\n\nThe answer is {answer}.",
        f"To find {a} - {b}, I'll subtract:\n\n{a} - {b} = {answer}\n\nSo the result is {answer}.",
        f"Subtracting {b} from {a}:\n\n{a} - {b} = {answer}\n\nThe answer is {answer}.",
        f"Let me calculate this subtraction.\n\n{a} - {b} = {answer}\n\nTherefore, the answer is {answer}.",
        f"I need to subtract {b} from {a}.\n\n{a} - {b} = {answer}\n\nThe result is {answer}.",
    ]
    return random.choice(templates)


def generate_cot_multiplication(a, b, answer):
    """Generate chain-of-thought for multiplication."""
    templates = [
        f"Let me multiply these numbers.\n\n{a} × {b} = {answer}\n\nThe answer is {answer}.",
        f"To find {a} × {b}, I'll multiply:\n\n{a} × {b} = {answer}\n\nSo the result is {answer}.",
        f"Multiplying {a} by {b}:\n\n{a} × {b} = {answer}\n\nThe answer is {answer}.",
        f"Let me calculate this multiplication.\n\n{a} × {b} = {answer}\n\nTherefore, the answer is {answer}.",
        f"I need to multiply {a} and {b}.\n\n{a} × {b} = {answer}\n\nThe result is {answer}.",
    ]
    return random.choice(templates)


def generate_cot_division(a, b, answer):
    """Generate chain-of-thought for division."""
    templates = [
        f"Let me divide {a} by {b}.\n\n{a} ÷ {b} = {answer}\n\nThe answer is {answer}.",
        f"To find {a} ÷ {b}, I'll divide:\n\n{a} ÷ {b} = {answer}\n\nSo the result is {answer}.",
        f"Dividing {a} by {b}:\n\n{a} ÷ {b} = {answer}\n\nThe answer is {answer}.",
        f"Let me calculate this division.\n\n{a} ÷ {b} = {answer}\n\nTherefore, the answer is {answer}.",
        f"I need to divide {a} by {b}.\n\n{a} ÷ {b} = {answer}\n\nThe result is {answer}.",
    ]
    return random.choice(templates)


COT_GENERATORS = {
    "+": generate_cot_addition,
    "-": generate_cot_subtraction,
    "*": generate_cot_multiplication,
    "/": generate_cot_division,
}


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_sample(op=None, difficulty=None):
    """Generate a single SFT training sample in chat format."""
    if op is None:
        op = random.choice(["+", "-", "*", "/"])
    if difficulty is None:
        r = random.random()
        cumulative = 0
        for diff, weight in DIFFICULTY_WEIGHTS.items():
            cumulative += weight
            if r <= cumulative:
                difficulty = diff
                break

    a, b = generate_numbers(difficulty, op)
    answer = compute_answer(a, b, op)

    # Generate question
    question = random.choice(QUESTION_TEMPLATES[op]).format(a=a, b=b)

    # Generate chain-of-thought response
    response = COT_GENERATORS[op](a, b, answer)

    # Chat format matching Qwen's template
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": response},
    ]

    return {
        "messages": messages,
        "question": question,
        "answer": answer,
        "op": op,
        "difficulty": difficulty,
    }


def generate_dataset(n_samples=50000, output_path="data/sft_train.jsonl"):
    """Generate the full SFT dataset."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    samples = []
    for i in range(n_samples):
        sample = generate_sample()
        samples.append(sample)

    # Shuffle
    random.shuffle(samples)

    # Write JSONL
    with open(output_path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")

    # Stats
    from collections import Counter
    ops = Counter(s["op"] for s in samples)
    diffs = Counter(s["difficulty"] for s in samples)
    ans_range = (min(s["answer"] for s in samples), max(s["answer"] for s in samples))

    print(f"Generated {len(samples)} samples -> {output_path}")
    print(f"  Ops: {dict(ops)}")
    print(f"  Difficulties: {dict(diffs)}")
    print(f"  Answer range: [{ans_range[0]}, {ans_range[1]}]")
    print(f"  Sample question: {samples[0]['question']}")
    print(f"  Sample response: {samples[0]['messages'][1]['content'][:100]}...")

    return samples


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50000, help="Number of samples")
    p.add_argument("--output", default="data/sft_train.jsonl")
    args = p.parse_args()

    generate_dataset(args.n, args.output)
