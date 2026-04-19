"""
Token-length analysis for training examples.
Helps decide the right max_seq_length for train.py.

Usage:
    # Fast: character-based estimate (no model needed)
    python test/test_token_lengths.py

    # Accurate: use a real tokenizer (must be downloaded locally)
    python test/test_token_lengths.py --tokenizer /path/to/tokenizer
    python test/test_token_lengths.py --tokenizer mistralai/Mistral-7B-v0.1
"""

import sys
import os
import argparse
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.data_utils import format_training_example, detect_task


def char_estimate(text: str) -> int:
    """Rough token estimate: 1 token ≈ 4 characters (common rule of thumb)."""
    return max(1, len(text) // 4)


def percentile(sorted_vals: list, p: float) -> int:
    idx = int(len(sorted_vals) * p / 100)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


def recommend_max_seq_length(p99: int) -> int:
    """Round p99 up to the nearest power of 2, minimum 512."""
    val = max(512, p99)
    power = 1
    while power < val:
        power *= 2
    return power


def print_stats(label: str, lengths: list[int]) -> int:
    lengths_sorted = sorted(lengths)
    p50  = percentile(lengths_sorted, 50)
    p90  = percentile(lengths_sorted, 90)
    p95  = percentile(lengths_sorted, 95)
    p99  = percentile(lengths_sorted, 99)
    p100 = lengths_sorted[-1]

    print(f"\n{'─' * 55}")
    print(f"  {label}")
    print(f"{'─' * 55}")
    print(f"  count : {len(lengths)}")
    print(f"  mean  : {sum(lengths) / len(lengths):.0f}")
    print(f"  p50   : {p50}")
    print(f"  p90   : {p90}")
    print(f"  p95   : {p95}")
    print(f"  p99   : {p99}")
    print(f"  max   : {p100}")
    return p99


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer", default=None,
        help="Path or HuggingFace repo ID of a tokenizer. If omitted, uses char/4 estimate."
    )
    args = parser.parse_args()

    csv_path = os.path.join(project_root, "data_local", "train.csv")
    print(f"Loading dataset from: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        return

    # Set up tokenizer
    tokenize = None
    if args.tokenizer:
        try:
            from transformers import AutoTokenizer
            print(f"Loading tokenizer: {args.tokenizer} ...")
            tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
            tokenize = lambda text: len(tok.encode(text, add_special_tokens=False))
            print("Tokenizer loaded. Using real token counts.\n")
        except Exception as e:
            print(f"Warning: Could not load tokenizer ({e}). Falling back to char/4 estimate.\n")
            tokenize = char_estimate
    else:
        print("No tokenizer specified. Using char/4 estimate (accurate within ~20%).\n")
        tokenize = char_estimate

    prompt_lengths    = []
    formatted_lengths = []
    task_lengths      = {task: [] for task in
                         ["bit_manipulation", "encryption", "unit_conversion",
                          "gravity", "roman", "equation", "unknown"]}

    print("Analyzing all training examples...")
    for _, row in df.iterrows():
        prompt = str(row['prompt'])
        answer = str(row['answer'])
        task   = detect_task(prompt)

        try:
            formatted = format_training_example(prompt, answer)
        except Exception:
            continue

        p_len = tokenize(prompt)
        f_len = tokenize(formatted)

        prompt_lengths.append(p_len)
        formatted_lengths.append(f_len)
        task_lengths.get(task, task_lengths["unknown"]).append(f_len)

    # Overall stats
    p99_prompt    = print_stats("RAW PROMPT lengths (tokens)", prompt_lengths)
    p99_formatted = print_stats("FORMATTED TRAINING EXAMPLE lengths (tokens)", formatted_lengths)

    # Per-task stats
    print(f"\n{'─' * 55}")
    print("  PER-TASK formatted lengths (tokens)")
    print(f"{'─' * 55}")
    print(f"  {'Task':<20} {'count':>6} {'mean':>6} {'max':>6} {'p95':>6}")
    print(f"  {'─'*20} {'─'*6} {'─'*6} {'─'*6} {'─'*6}")
    for task, lens in task_lengths.items():
        if not lens:
            continue
        s = sorted(lens)
        p95 = percentile(s, 95)
        print(f"  {task:<20} {len(lens):>6} {sum(lens)/len(lens):>6.0f} {max(lens):>6} {p95:>6}")

    # Recommendation
    recommended = recommend_max_seq_length(p99_formatted)
    current     = 2048
    print(f"\n{'═' * 55}")
    print(f"  RECOMMENDATION")
    print(f"{'═' * 55}")
    print(f"  p99 formatted length : {p99_formatted} tokens")
    print(f"  Recommended max_seq  : {recommended}  (next power of 2 above p99)")
    print(f"  Current in train.py  : {current}")
    if recommended <= current:
        print(f"  => current {current} is sufficient. No change needed.")
    else:
        print(f"  => consider increasing max_seq_length to {recommended} in src/train.py.")
    print(f"{'═' * 55}\n")

    if not args.tokenizer:
        print("Tip: re-run with --tokenizer for exact counts, e.g.:")
        print("  python test/test_token_lengths.py --tokenizer mistralai/Mistral-7B-v0.1\n")


if __name__ == "__main__":
    main()
