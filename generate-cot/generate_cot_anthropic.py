"""
Generate CoT / answer data using Anthropic Claude API.

Three modes:
  solve   — model solves the puzzle on its own (no answer hint), single shot.
  explain — teacher-forcing: model is given the correct answer and writes
             step-by-step reasoning, single shot.
  hybrid  — for each row: K-sample solve (self-consistency, majority vote);
             if voted answer matches ground truth, keep that CoT; otherwise
             fall back to a teacher-forced explain call. Achieves ~100%
             coverage with quality-tiered CoTs. Uses task-specific system
             prompts (bit_manipulation / encryption / unit_conversion /
             gravity / roman / equation / unknown).

Output schema (training-ready, consumed by src.data_utils.build_sft_dataset):
  id, prompt, answer, type, generated_cot,
  solve_succeeded, vote_count, attempts_used, extracted_answer

Usage:
    # Hybrid (recommended) — 100% coverage, K=3 self-consistency
    python generate-cot/generate_cot_anthropic.py --hybrid --k 3 --concurrency 20

    # Smoke test
    python generate-cot/generate_cot_anthropic.py --hybrid --k 3 --limit 60 \\
        --output cot_output/smoke.csv --checkpoint cot_output/smoke_ckpt.csv

    # Resume from checkpoint
    python generate-cot/generate_cot_anthropic.py --hybrid --k 3 --resume

    # Legacy single-shot solve / explain
    python generate-cot/generate_cot_anthropic.py --mode solve
    python generate-cot/generate_cot_anthropic.py --mode explain
"""

import asyncio
import argparse
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from anthropic import AsyncAnthropic, RateLimitError, APIError, APIStatusError
from dotenv import load_dotenv

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Make src.data_utils importable (script lives in generate-cot/, sibling of src/).
# `datasets` is only present in the Kaggle/training env, not always locally — so
# fall back to an inlined copy of detect_task that mirrors src/data_utils.py.
sys.path.insert(0, str(PROJECT_ROOT))
try:
    from src.data_utils import detect_task  # noqa: E402
except ImportError:
    _TASK_PATTERNS = {
        "bit_manipulation": "bit manipulation rule",
        "encryption":       "encryption rules are used on text",
        "unit_conversion":  "unit conversion is applied",
        "gravity":          "gravitational constant has been secretly changed",
        "roman":            "secretly converted into a different numeral system",
        "equation":         "transformation rules is applied to equations",
    }

    def detect_task(prompt: str) -> str:  # noqa: E302
        prompt_lower = prompt.lower()
        for task, pattern in _TASK_PATTERNS.items():
            if pattern in prompt_lower:
                return task
        return "unknown"

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
INPUT_CSV = PROJECT_ROOT / "data_local" / "train.csv"
OUTPUT_CSV = PROJECT_ROOT / "cot_output" / "train_cot_haiku45_hybrid.csv"
CHECKPOINT_CSV = PROJECT_ROOT / "cot_output" / "checkpoint_hybrid.csv"
CHECKPOINT_INTERVAL = 50  # save every N completed rows

MAX_RETRIES = 8
BASE_DELAY = 2  # seconds — doubles on each retry (2, 4, 8, 16, …)

# -------------------------------------------------------------------
# Universal directives — appended to every system prompt
# -------------------------------------------------------------------
_BOX_DIRECTIVE = (
    "End your response with `\\boxed{ANSWER}` containing ONLY the bare answer — "
    "no `\\text{}`, no units, no quotes, no surrounding punctuation."
)

_EXPLAIN_DIRECTIVE = (
    "You are GIVEN the correct answer. Derive it from the examples. "
    "The value inside `\\boxed{}` MUST exactly match the provided answer."
)

# -------------------------------------------------------------------
# Task-specialized SOLVE prompts
# -------------------------------------------------------------------

SYSTEM_BIT = (
    "You are a precise reasoning assistant solving 8-bit binary transformation puzzles. "
    "The hidden rule is built from these primitives: bit shifts (left/right, by k), "
    "bit rotations (left/right, by k), XOR / AND / OR / NOT against a fixed mask, "
    "bit-pair swaps, nibble swaps, reversal, and majority / choice (MAJ/CH) functions over "
    "groups of bits. The transformation is a deterministic composition of one or two such ops.\n\n"
    "Method:\n"
    "1. For each example, compare input vs. output bit by bit; note moved/inverted positions.\n"
    "2. Hypothesize the operation chain (e.g. 'rotate-left-3 then XOR with 0x55').\n"
    "3. Verify on ALL examples before applying to the test input.\n"
    "4. Output the result as the same-format 8-bit binary string the examples use.\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_ENCRYPTION = (
    "You are a precise reasoning assistant solving text-encryption puzzles. "
    "The cipher is one of: Caesar shift (any k), Atbash, simple monoalphabetic substitution, "
    "letter-position arithmetic (e.g. shift by index), reverse-string, or a small composition. "
    "Case and non-letter characters are usually preserved.\n\n"
    "Method:\n"
    "1. Align example input/output letter by letter; compute per-letter shift in [0..25].\n"
    "2. If shifts are constant -> Caesar. If `shift = 25 - position` -> Atbash. "
    "If shifts depend on index -> positional arithmetic. Otherwise look for a substitution table.\n"
    "3. Verify the rule on EVERY example, then apply to the test input.\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_UNIT = (
    "You are a precise reasoning assistant solving unit-conversion puzzles. "
    "The hidden rule is a linear transform `output = a * input + b` where (a, b) are constants "
    "to be inferred from the examples (often `b = 0`).\n\n"
    "Method:\n"
    "1. From two examples (x1, y1), (x2, y2) solve a = (y2 - y1) / (x2 - x1), b = y1 - a*x1.\n"
    "2. Verify a, b reproduce ALL examples (allow ±0.01 rounding).\n"
    "3. Apply to the test input. Round to the precision the examples use.\n"
    "4. Report the bare numeric answer (no units, no commas).\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_GRAVITY = (
    "You are a precise reasoning assistant solving altered-gravity free-fall puzzles. "
    "The model is `d = 0.5 * g * t^2` (or rearrangements `t = sqrt(2d/g)`, `g = 2d/t^2`) "
    "where the gravitational constant g has been secretly changed to a value you must infer.\n\n"
    "Method:\n"
    "1. From an example (d, t), compute g_eff = 2 * d / t^2.\n"
    "2. Verify g_eff is consistent (±0.01) across ALL examples.\n"
    "3. Apply the same g_eff to the test input. Solve for the requested unknown.\n"
    "4. Report the bare numeric answer to the precision the examples use.\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_ROMAN = (
    "You are a precise reasoning assistant solving Roman-numeral / numeral-system puzzles. "
    "Numbers may be in standard Roman numerals (I, V, X, L, C, D, M with subtractive notation: "
    "IV=4, IX=9, XL=40, XC=90, CD=400, CM=900) or a related symbol-substitution system inferred "
    "from the examples. An arithmetic operation (add / subtract / multiply / divide) is then applied.\n\n"
    "Method:\n"
    "1. Decode each example's symbols to integers; identify the operation.\n"
    "2. Verify the operation reproduces ALL example outputs.\n"
    "3. Apply to the test input and ENCODE the result back into the puzzle's numeral system.\n"
    "4. Use UPPERCASE for Roman numerals.\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_EQUATION = (
    "You are a precise reasoning assistant solving equation-transformation puzzles. "
    "A deterministic symbolic rule is applied to each input equation: e.g. swap two variables, "
    "negate a side, multiply both sides by a constant, replace `+` with `-`, transpose terms, "
    "or substitute one variable for another.\n\n"
    "Method:\n"
    "1. Compare example input vs. output equations to identify which structural change occurred.\n"
    "2. Verify the same change reproduces ALL examples exactly (whitespace-insensitive).\n"
    "3. Apply the change to the test input. Preserve the equation's formatting style.\n\n"
    + _BOX_DIRECTIVE
)

SYSTEM_GENERIC = (
    "You are a precise reasoning assistant. "
    "Analyze the given examples to identify the hidden rule, then apply it to the new input. "
    "Verify the rule holds on EVERY example before committing.\n\n"
    + _BOX_DIRECTIVE
)

TASK_SOLVE_PROMPTS = {
    "bit_manipulation": SYSTEM_BIT,
    "encryption":       SYSTEM_ENCRYPTION,
    "unit_conversion":  SYSTEM_UNIT,
    "gravity":          SYSTEM_GRAVITY,
    "roman":            SYSTEM_ROMAN,
    "equation":         SYSTEM_EQUATION,
    "unknown":          SYSTEM_GENERIC,
}

# -------------------------------------------------------------------
# Task-specialized EXPLAIN prompts (teacher-forced)
# -------------------------------------------------------------------

def _explain_variant(solve_prompt: str) -> str:
    """Build an explain prompt by appending the teacher-forcing directive."""
    return solve_prompt + "\n\n" + _EXPLAIN_DIRECTIVE

TASK_EXPLAIN_PROMPTS = {
    task: _explain_variant(prompt) for task, prompt in TASK_SOLVE_PROMPTS.items()
}

USER_EXPLAIN_TEMPLATE = (
    "{prompt}\n\n"
    "The correct answer is: {answer}\n\n"
    "Write step-by-step reasoning that explains how to derive this answer "
    "from the examples, then conclude with \\boxed{{{answer}}}."
)

# -------------------------------------------------------------------
# Answer extraction & normalization
# -------------------------------------------------------------------

_LATEX_WRAPPERS = ("\\text", "\\mathrm", "\\mathbf", "\\operatorname")

_UNIT_TRAIL_RE = re.compile(
    r'\s*(meters?|metres?|seconds?|kilograms?|kg|cm|mm|km|°|deg|degrees?|m|s)\s*$',
    flags=re.IGNORECASE,
)


def _find_last_balanced_boxed(text: str) -> str | None:
    """Find the LAST `\\boxed{...}` with balanced braces; return the content."""
    last = None
    i = 0
    n = len(text)
    while i < n:
        idx = text.find("\\boxed{", i)
        if idx < 0:
            break
        depth = 1
        j = idx + len("\\boxed{")
        start = j
        while j < n and depth > 0:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    last = text[start:j]
                    break
            j += 1
        i = j + 1 if depth == 0 else n
    return last


def _strip_latex_wrappers(s: str) -> str:
    """Iteratively strip `\\text{...}`, `\\mathrm{...}`, etc. with balanced braces."""
    changed = True
    while changed:
        changed = False
        for wrap in _LATEX_WRAPPERS:
            tag = wrap + "{"
            idx = s.find(tag)
            if idx < 0:
                continue
            depth = 1
            j = idx + len(tag)
            start = j
            while j < len(s) and depth > 0:
                c = s[j]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        s = s[:idx] + s[start:j] + s[j + 1:]
                        changed = True
                        break
                j += 1
            if changed:
                break
    return s


def _safe_strip_units(s: str) -> str:
    """Strip a trailing unit token ONLY if the remaining string parses as a number.

    Without this guard, naive trailing-`s`/`m` stripping mangles non-numeric answers
    like `watches` -> `watche` (encryption) or `XLM` -> `XL` (roman).
    """
    candidate = _UNIT_TRAIL_RE.sub("", s).strip()
    if candidate == s or not candidate:
        return s
    try:
        float(candidate.replace(",", ""))
        return candidate
    except ValueError:
        return s


def extract_boxed(text: str) -> str:
    """Extract content from the LAST `\\boxed{...}` with balanced braces.

    - Iteratively strips LaTeX wrappers (`\\text{}`, `\\mathrm{}`, ...).
    - Strips `$...$`, surrounding braces, quotes, trailing units (numeric only).
    - Falls back to the last non-empty line if no `\\boxed{}` is found.
    """
    raw = _find_last_balanced_boxed(text)
    if raw is None:
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        raw = lines[-1] if lines else ""
    raw = raw.strip()
    raw = _strip_latex_wrappers(raw)
    # Strip $...$ (LaTeX inline math)
    raw = re.sub(r'\$+([^$]*)\$+', r'\1', raw)
    # Strip surrounding braces
    while raw.startswith("{") and raw.endswith("}"):
        raw = raw[1:-1].strip()
    # Strip surrounding quotes
    raw = raw.strip().strip("'\"`").strip()
    # Strip trailing units (only if the result still parses as a number)
    raw = _safe_strip_units(raw)
    return raw


# -------------------------------------------------------------------
# Per-task answer normalization (used for vote bucketing AND ground-truth match)
# -------------------------------------------------------------------

_BIT_CLEAN_RE = re.compile(r'[\s_]+')


def _bit_to_int(s: str) -> int | None:
    """Parse '01100110', '102', '0x66' to a base-10 int. Returns None on failure."""
    s = _BIT_CLEAN_RE.sub("", s).lower().strip()
    if not s:
        return None
    try:
        if s.startswith("0b"):
            return int(s[2:], 2)
        if s.startswith("0x"):
            return int(s[2:], 16)
        # Pure binary string -> base 2 if every char is 0/1 and len is "binary-ish"
        if set(s) <= {"0", "1"} and len(s) >= 4:
            return int(s, 2)
        return int(s, 10)
    except ValueError:
        return None


def _to_float(s: str) -> float | None:
    try:
        return float(s.strip().replace(",", ""))
    except (ValueError, TypeError):
        return None


def normalize_for_task(value: str, task: str) -> str:
    """Canonical string form of an answer for vote bucketing."""
    if value is None:
        return ""
    s = str(value).strip()
    if task == "bit_manipulation":
        n = _bit_to_int(s)
        return f"int:{n}" if n is not None else f"raw:{s.lower()}"
    if task == "encryption":
        return re.sub(r"\s+", " ", s.lower()).strip()
    if task in ("unit_conversion", "gravity"):
        f = _to_float(s)
        return f"num:{f:.4f}" if f is not None else f"raw:{s}"
    if task == "roman":
        return s.upper().strip()
    if task == "equation":
        return re.sub(r"\s+", "", s)
    return s


def answers_match(expected: str, predicted: str, task: str | None = None,
                  tol: float = 0.05) -> bool:
    """Match expected vs predicted; uses task-aware normalization when task given."""
    if expected is None or predicted is None:
        return False
    e, p = str(expected).strip(), str(predicted).strip()
    if e == p:
        return True
    if task is not None:
        ne = normalize_for_task(e, task)
        np_ = normalize_for_task(p, task)
        if ne == np_ and ne:
            return True
        if task in ("unit_conversion", "gravity"):
            ef, pf = _to_float(e), _to_float(p)
            if ef is not None and pf is not None:
                return abs(ef - pf) <= tol
            return False
    # Generic numeric tolerance fallback
    ef, pf = _to_float(e), _to_float(p)
    if ef is not None and pf is not None:
        return abs(ef - pf) <= tol
    return False


# -------------------------------------------------------------------
# Single API call (with retry/backoff)
# -------------------------------------------------------------------

async def _single_call(client, system, user_msg, model, temperature, max_tokens,
                       semaphore, stats, row_id):
    """One Anthropic call with retry/backoff. Returns (cot_text, extracted) or None."""
    async with semaphore:
        for attempt in range(MAX_RETRIES):
            try:
                response = await client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=temperature,
                )
                cot_text = response.content[0].text
                extracted = extract_boxed(cot_text)
                stats["attempts_total"] += 1
                return cot_text, extracted

            except RateLimitError:
                delay = BASE_DELAY * (2 ** attempt)
                stats["rate_limits"] += 1
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(delay)
                else:
                    print(f"  [FAILED] Row {row_id}: rate limit after {MAX_RETRIES} retries")
                    return None

            except (APIError, APIStatusError) as e:
                delay = BASE_DELAY * (2 ** attempt)
                if attempt < MAX_RETRIES - 1:
                    print(f"  [API Error] Row {row_id}: {e}, retry in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    print(f"  [FAILED] Row {row_id}: {e}")
                    return None

            except Exception as e:
                print(f"  [FAILED] Row {row_id}: unexpected: {e}")
                return None
        return None


# -------------------------------------------------------------------
# Stage 1: solve with self-consistency (K samples, majority vote)
# -------------------------------------------------------------------

async def _solve_self_consistency(client, row, K, temperature, model,
                                  semaphore, stats, task):
    system = TASK_SOLVE_PROMPTS.get(task, SYSTEM_GENERIC)
    user_msg = str(row["prompt"])
    candidates = await asyncio.gather(*[
        _single_call(client, system, user_msg, model, temperature, 2048,
                     semaphore, stats, row["id"])
        for _ in range(K)
    ])
    valid = [c for c in candidates if c is not None]
    if not valid:
        return None
    buckets = [(cot, ans, normalize_for_task(ans, task)) for cot, ans in valid]
    counter = Counter(norm for _, _, norm in buckets if norm)
    if not counter:
        # Every candidate normalized to empty — fall back to first valid
        cot, ans = valid[0]
        return {"cot_text": cot, "extracted": ans, "vote_count": 0,
                "candidates_returned": len(valid)}
    top_norm, top_count = counter.most_common(1)[0]
    winners = sorted(
        [(cot, ans) for cot, ans, n in buckets if n == top_norm],
        key=lambda x: len(x[0]),
    )
    chosen_cot, chosen_ans = winners[0]
    return {"cot_text": chosen_cot, "extracted": chosen_ans,
            "vote_count": top_count, "candidates_returned": len(valid)}


def _row_base(row, task):
    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "answer": row["answer"],
        "type": task,
    }


# -------------------------------------------------------------------
# Hybrid generator: solve (K) -> answer match? -> else explain fallback
# -------------------------------------------------------------------

async def _hybrid_generate(client, row, K, temperature, model, semaphore, stats):
    task = detect_task(str(row["prompt"]))
    solve = await _solve_self_consistency(client, row, K, temperature, model,
                                          semaphore, stats, task)
    attempts = K
    if solve is not None and answers_match(str(row["answer"]), solve["extracted"], task):
        stats["solve_ok"] += 1
        return {
            **_row_base(row, task),
            "generated_cot": solve["cot_text"],
            "solve_succeeded": True,
            "vote_count": solve["vote_count"],
            "attempts_used": attempts,
            "extracted_answer": solve["extracted"],
        }

    # Stage 2: teacher-forced explain
    explain_sys = TASK_EXPLAIN_PROMPTS.get(task, _explain_variant(SYSTEM_GENERIC))
    explain_user = USER_EXPLAIN_TEMPLATE.format(prompt=row["prompt"], answer=row["answer"])
    out = await _single_call(client, explain_sys, explain_user, model, 0.2, 2048,
                             semaphore, stats, row["id"])
    attempts += 1
    if out is None:
        stats["both_failed"] += 1
        return None
    cot, _ = out
    stats["explain_fallback"] += 1
    return {
        **_row_base(row, task),
        "generated_cot": cot,
        "solve_succeeded": False,
        "vote_count": 0,
        "attempts_used": attempts,
        "extracted_answer": "",
    }


# -------------------------------------------------------------------
# Legacy single-shot path (mode=solve / mode=explain) — kept for back-compat
# -------------------------------------------------------------------

async def _legacy_generate(client, row, semaphore, stats, model, mode):
    task = detect_task(str(row["prompt"]))
    if mode == "explain":
        system = TASK_EXPLAIN_PROMPTS.get(task, _explain_variant(SYSTEM_GENERIC))
        user_msg = USER_EXPLAIN_TEMPLATE.format(prompt=row["prompt"], answer=row["answer"])
        temperature = 0.3
    else:
        system = TASK_SOLVE_PROMPTS.get(task, SYSTEM_GENERIC)
        user_msg = str(row["prompt"])
        temperature = 0.0

    out = await _single_call(client, system, user_msg, model, temperature, 2048,
                             semaphore, stats, row["id"])
    if out is None:
        stats["both_failed"] += 1
        return None
    cot_text, extracted = out
    matched = answers_match(str(row["answer"]), extracted, task)
    if matched:
        stats["solve_ok"] += 1
    else:
        stats["explain_fallback"] += 1
    return {
        **_row_base(row, task),
        "generated_cot": cot_text,
        "solve_succeeded": bool(matched),
        "vote_count": 0,
        "attempts_used": 1,
        "extracted_answer": extracted,
    }


# -------------------------------------------------------------------
# Dispatcher
# -------------------------------------------------------------------

async def generate_cot_for_row(client, row, semaphore, stats, total, model, mode,
                               hybrid, K, temperature):
    if hybrid:
        return await _hybrid_generate(client, row, K, temperature, model, semaphore, stats)
    return await _legacy_generate(client, row, semaphore, stats, model, mode)


# -------------------------------------------------------------------
# Checkpoint I/O
# -------------------------------------------------------------------

REQUIRED_COLS = {"id", "prompt", "answer", "type", "generated_cot"}


def load_checkpoint(checkpoint_path: Path) -> tuple[set, list]:
    if not checkpoint_path.exists():
        return set(), []
    df = pd.read_csv(checkpoint_path)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Checkpoint at {checkpoint_path} is missing required columns: {sorted(missing)}. "
            "It is from the old single-shot pipeline; delete it or pass a different "
            "--checkpoint path before resuming."
        )
    completed_ids = set(df["id"].astype(str).tolist())
    results = df.to_dict("records")
    print(f"[Resume] Loaded {len(completed_ids)} completed rows from {checkpoint_path}")
    return completed_ids, results


def save_checkpoint(results: list, checkpoint_path: Path):
    if not results:
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(checkpoint_path, index=False)


def save_final(results: list, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\n{'='*60}")
    print(f"[Done] Saved {len(df)} rows to {output_path}")
    if "solve_succeeded" in df.columns and len(df):
        solved = int(df["solve_succeeded"].sum())
        print(f"[Done] Solve-succeeded: {solved}/{len(df)} ({100*solved/len(df):.1f}%)")
        if "type" in df.columns:
            print("[Done] Solve rate by task:")
            by_task = df.groupby("type")["solve_succeeded"].agg(["mean", "count"])
            for task, row in by_task.iterrows():
                print(f"        {task:<18} {row['mean']:.2f}  (n={int(row['count'])})")
        if "vote_count" in df.columns:
            solved_df = df[df["solve_succeeded"] == True]  # noqa: E712
            if len(solved_df):
                print(f"[Done] Mean vote_count on solved rows: {solved_df['vote_count'].mean():.2f}")
        if "attempts_used" in df.columns:
            print(f"[Done] Total attempts_used (rows): {int(df['attempts_used'].sum())}")
    print(f"{'='*60}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

async def main(args):
    output_path = Path(args.output) if args.output else OUTPUT_CSV
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_CSV

    df = pd.read_csv(INPUT_CSV)
    print(f"[Data] Loaded {len(df)} rows from {INPUT_CSV}")

    if args.limit:
        df = df.head(args.limit)
        print(f"[Data] Limited to first {args.limit} rows")

    completed_ids, results = (load_checkpoint(checkpoint_path) if args.resume
                              else (set(), []))

    remaining = df[~df["id"].astype(str).isin(completed_ids)]
    print(f"[Data] {len(remaining)} rows remaining to process")

    if len(remaining) == 0:
        print("[Data] All rows already processed!")
        save_final(results, output_path)
        return

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[Error] ANTHROPIC_API_KEY not found in .env file")
        sys.exit(1)
    api_key = api_key.strip()

    client = AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(args.concurrency)

    stats = {
        "solve_ok": 0,
        "explain_fallback": 0,
        "both_failed": 0,
        "rate_limits": 0,
        "attempts_total": 0,
    }
    total = len(remaining)
    start_time = time.time()

    print(f"\n[Start] Processing {total} rows")
    print(f"[Start] Model: {args.model}")
    print(f"[Start] Mode: {'hybrid (K=' + str(args.k) + ')' if args.hybrid else args.mode}")
    print(f"[Start] Temperature: {args.temperature}")
    print(f"[Start] Concurrency: {args.concurrency}")
    print(f"[Start] Output: {output_path}")
    print(f"[Start] Checkpoint: {checkpoint_path}")
    print()

    rows = remaining.to_dict("records")
    for batch_start in range(0, len(rows), CHECKPOINT_INTERVAL):
        batch = rows[batch_start: batch_start + CHECKPOINT_INTERVAL]

        tasks = [
            generate_cot_for_row(client, row, semaphore, stats, total,
                                 args.model, args.mode, args.hybrid,
                                 args.k, args.temperature)
            for row in batch
        ]
        batch_results = await asyncio.gather(*tasks)

        for r in batch_results:
            if r is not None:
                results.append(r)

        save_checkpoint(results, checkpoint_path)

        elapsed = time.time() - start_time
        done = stats["solve_ok"] + stats["explain_fallback"] + stats["both_failed"]
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        print(
            f"[Progress] {done}/{total} "
            f"({100*done/total:.1f}%) | "
            f"solved: {stats['solve_ok']} | "
            f"fallback: {stats['explain_fallback']} | "
            f"failed: {stats['both_failed']} | "
            f"rate_hit: {stats['rate_limits']} | "
            f"calls: {stats['attempts_total']} | "
            f"{rate:.2f} rows/s | "
            f"ETA: {eta/60:.0f}min"
        )

    save_final(results, output_path)

    # Cost estimate (Haiku 4.5 list pricing: $1/MTok in, $5/MTok out)
    # Rough: ~700 tok in, ~600 tok out per call -> 0.7*$1e-6 + 0.6*$5e-6 = ~$3.7e-6/call
    est_cost = stats["attempts_total"] * 3.7e-6
    print(f"[Cost] Total Haiku calls: {stats['attempts_total']}  "
          f"est. cost ~${est_cost:.2f} (Haiku 4.5 list, rough)")

    if checkpoint_path.exists() and stats["both_failed"] == 0:
        checkpoint_path.unlink()
        print(f"[Cleanup] Removed checkpoint file {checkpoint_path} (all rows succeeded)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate CoT / answer data using Anthropic Claude API"
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Anthropic model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--mode", choices=["solve", "explain"], default="solve",
                        help="Legacy single-shot mode (ignored when --hybrid). Default: solve")
    parser.add_argument("--hybrid", action="store_true",
                        help="Enable solve(K)->explain hybrid pipeline (recommended)")
    parser.add_argument("--k", type=int, default=3,
                        help="Self-consistency samples per row in hybrid mode (default: 3)")
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="Sampling temperature for solve calls (default: 0.3)")
    parser.add_argument("--concurrency", type=int, default=10,
                        help="Max concurrent API calls (default: 10)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint (skip already-completed rows)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N rows (for testing)")
    parser.add_argument("--output", type=str, default=None,
                        help="Override OUTPUT_CSV path")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Override CHECKPOINT_CSV path")
    args = parser.parse_args()

    asyncio.run(main(args))
