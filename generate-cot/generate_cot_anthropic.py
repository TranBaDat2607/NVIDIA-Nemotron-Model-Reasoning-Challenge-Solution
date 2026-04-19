"""
Generate CoT / answer data using Anthropic Claude API.

Two modes:
  solve   — model solves the puzzle on its own (no answer hint).
             Used as a quality filter: only rows with answer_match=True are
             kept for training. Cheaper, good for Option 1 (answer-only training).
  explain — teacher-forcing: model is given the correct answer and writes
             step-by-step reasoning. Used for Option 2 (full CoT training).

Usage:
    # Option 1: quality-filter with Haiku (default)
    python generate-cot/generate_cot_anthropic.py
    python generate-cot/generate_cot_anthropic.py --concurrency 20
    python generate-cot/generate_cot_anthropic.py --resume

    # Option 2: full CoT with Sonnet (for later)
    python generate-cot/generate_cot_anthropic.py --mode explain --model claude-sonnet-4-20250514

    # Test with a small subset
    python generate-cot/generate_cot_anthropic.py --limit 100
"""

import asyncio
import argparse
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
from anthropic import AsyncAnthropic, RateLimitError, APIError, APIStatusError
from dotenv import load_dotenv

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
INPUT_CSV = PROJECT_ROOT / "data_local" / "train.csv"
OUTPUT_CSV = PROJECT_ROOT / "cot_output" / "train_cot_llm.csv"
CHECKPOINT_CSV = PROJECT_ROOT / "cot_output" / "checkpoint.csv"
CHECKPOINT_INTERVAL = 50  # save every N completed rows

MAX_RETRIES = 8
BASE_DELAY = 2  # seconds — doubles on each retry (2, 4, 8, 16, …)

# -------------------------------------------------------------------
# Prompt templates — two modes
# -------------------------------------------------------------------

# Mode: solve  (model solves on its own — quality filter)
SYSTEM_SOLVE = (
    "You are a precise reasoning assistant. "
    "Analyze the given examples to identify the hidden rule, then apply it to the new input. "
    "Always end your response with \\boxed{answer}."
)

USER_SOLVE = "{prompt}"

# Mode: explain  (teacher-forcing — full CoT for training)
SYSTEM_EXPLAIN = (
    "You are a precise reasoning assistant solving logic puzzles. "
    "You will be given a puzzle with examples and a test input, along with the correct answer. "
    "Your job is to write clear, step-by-step reasoning that explains HOW to arrive at that answer "
    "from the given examples.\n\n"
    "Rules:\n"
    "- Analyze the examples to identify the hidden pattern or rule.\n"
    "- Apply the rule step-by-step to the test input.\n"
    "- Your reasoning MUST end with the answer inside \\boxed{answer}.\n"
    "- The answer inside \\boxed{} must EXACTLY match the provided correct answer.\n"
    "- Be concise but thorough."
)

USER_EXPLAIN = (
    "{prompt}\n\n"
    "The correct answer is: {answer}\n\n"
    "Write step-by-step reasoning that explains how to derive this answer "
    "from the examples, then conclude with \\boxed{{{answer}}}."
)

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def extract_boxed(text: str) -> str:
    """Extract content from \\boxed{...}; fallback to last non-empty line."""
    match = re.search(r'\\boxed\{([^}]+)\}', text)
    if match:
        raw = match.group(1).strip()
    else:
        lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
        raw = lines[-1] if lines else ""
    # Strip LaTeX wrappers: \text{...} with or without closing brace
    raw = re.sub(r'\\text\{([^}]*)\}', r'\1', raw)
    raw = re.sub(r'\\text\{', '', raw)
    # Remove trailing units (e.g. " m", " meters")
    raw = re.sub(r'\s+(m|meters|s|seconds)\s*$', '', raw.strip())
    return raw.strip()


def answers_match(expected: str, predicted: str, tol: float = 0.05) -> bool:
    """Check if answers match: exact string or within numerical tolerance."""
    if expected.strip() == predicted.strip():
        return True
    # Try numerical comparison
    try:
        e = float(expected.strip())
        p = float(predicted.strip())
        return abs(e - p) <= tol
    except (ValueError, TypeError):
        return False


# -------------------------------------------------------------------
# Core generation
# -------------------------------------------------------------------

async def generate_cot_for_row(client, row, semaphore, stats, total, model, mode):
    """Generate CoT for a single row with retry + exponential backoff."""
    async with semaphore:
        if mode == "explain":
            system_prompt = SYSTEM_EXPLAIN
            user_msg = USER_EXPLAIN.format(prompt=row["prompt"], answer=row["answer"])
            max_tokens = 2048
            temperature = 0.3
        else:  # solve
            system_prompt = SYSTEM_SOLVE
            user_msg = USER_SOLVE.format(prompt=row["prompt"])
            max_tokens = 2048
            temperature = 0.0

        for attempt in range(MAX_RETRIES):
            try:
                response = await client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=temperature,
                )
                cot_text = response.content[0].text
                extracted = extract_boxed(cot_text)
                answer_match = answers_match(str(row["answer"]), extracted)

                stats["completed"] += 1
                if answer_match:
                    stats["matched"] += 1

                return {
                    "id": row["id"],
                    "prompt": row["prompt"],
                    "answer": row["answer"],
                    "cot_text": cot_text,
                    "answer_match": answer_match,
                }

            except RateLimitError:
                delay = BASE_DELAY * (2 ** attempt)
                stats["rate_limits"] += 1
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(delay)
                else:
                    print(f"  [FAILED] Row {row['id']}: rate limit after {MAX_RETRIES} retries")
                    stats["failed"] += 1
                    return None

            except (APIError, APIStatusError) as e:
                delay = BASE_DELAY * (2 ** attempt)
                if attempt < MAX_RETRIES - 1:
                    print(f"  [API Error] Row {row['id']}: {e}, retry in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    print(f"  [FAILED] Row {row['id']}: {e}")
                    stats["failed"] += 1
                    return None

            except Exception as e:
                print(f"  [FAILED] Row {row['id']}: unexpected: {e}")
                stats["failed"] += 1
                return None


# -------------------------------------------------------------------
# Checkpoint I/O
# -------------------------------------------------------------------

def load_checkpoint() -> tuple[set, list]:
    """Return (completed_ids, result_rows) from checkpoint CSV."""
    if not CHECKPOINT_CSV.exists():
        return set(), []
    df = pd.read_csv(CHECKPOINT_CSV)
    completed_ids = set(df["id"].astype(str).tolist())
    results = df.to_dict("records")
    print(f"[Resume] Loaded {len(completed_ids)} completed rows from checkpoint")
    return completed_ids, results


def save_checkpoint(results: list):
    if not results:
        return
    CHECKPOINT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(CHECKPOINT_CSV, index=False)


def save_final(results: list):
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    matched = int(df["answer_match"].sum()) if "answer_match" in df.columns else 0
    print(f"\n{'='*60}")
    print(f"[Done] Saved {len(df)} rows to {OUTPUT_CSV}")
    print(f"[Done] Answer match: {matched}/{len(df)} ({100*matched/len(df):.1f}%)")
    print(f"{'='*60}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

async def main(args):
    # Load data
    df = pd.read_csv(INPUT_CSV)
    print(f"[Data] Loaded {len(df)} rows from {INPUT_CSV}")

    # Optional limit
    if args.limit:
        df = df.head(args.limit)
        print(f"[Data] Limited to first {args.limit} rows")

    # Resume from checkpoint
    completed_ids, results = load_checkpoint() if args.resume else (set(), [])

    # Filter to remaining rows
    remaining = df[~df["id"].astype(str).isin(completed_ids)]
    print(f"[Data] {len(remaining)} rows remaining to process")

    if len(remaining) == 0:
        print("[Data] All rows already processed!")
        save_final(results)
        return

    # Initialize client
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[Error] ANTHROPIC_API_KEY not found in .env file")
        sys.exit(1)
    api_key = api_key.strip()

    client = AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(args.concurrency)

    stats = {"completed": 0, "matched": 0, "failed": 0, "rate_limits": 0}
    total = len(remaining)
    start_time = time.time()

    model = args.model
    mode = args.mode

    print(f"\n[Start] Processing {total} rows")
    print(f"[Start] Model: {model}")
    print(f"[Start] Mode: {mode}")
    print(f"[Start] Concurrency: {args.concurrency}")
    print()

    # Process in batches for checkpointing
    rows = remaining.to_dict("records")

    for batch_start in range(0, len(rows), CHECKPOINT_INTERVAL):
        batch = rows[batch_start : batch_start + CHECKPOINT_INTERVAL]

        tasks = [
            generate_cot_for_row(client, row, semaphore, stats, total, model, mode)
            for row in batch
        ]
        batch_results = await asyncio.gather(*tasks)

        for r in batch_results:
            if r is not None:
                results.append(r)

        # Save checkpoint
        save_checkpoint(results)

        # Progress report
        elapsed = time.time() - start_time
        done = stats["completed"] + stats["failed"]
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        print(
            f"[Progress] {done}/{total} "
            f"({100*done/total:.1f}%) | "
            f"match: {stats['matched']} | "
            f"fail: {stats['failed']} | "
            f"rate_hit: {stats['rate_limits']} | "
            f"{rate:.1f} rows/s | "
            f"ETA: {eta/60:.0f}min"
        )

    # Save final output
    save_final(results)

    # Clean up checkpoint if everything succeeded
    if CHECKPOINT_CSV.exists() and stats["failed"] == 0:
        CHECKPOINT_CSV.unlink()
        print("[Cleanup] Removed checkpoint file (all rows succeeded)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate CoT / answer data using Anthropic Claude API"
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"Anthropic model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--mode", choices=["solve", "explain"], default="solve",
        help="solve = model solves on its own (quality filter); "
             "explain = teacher-forcing with answer (full CoT). Default: solve",
    )
    parser.add_argument(
        "--concurrency", type=int, default=10,
        help="Max concurrent API calls (default: 10)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint (skip already-completed rows)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N rows (for testing)",
    )
    args = parser.parse_args()

    asyncio.run(main(args))
