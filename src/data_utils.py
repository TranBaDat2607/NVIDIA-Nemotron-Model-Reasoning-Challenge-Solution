"""
Data utilities: dataset formatting, loading, and submission packaging.
Supports full Chain-of-Thought (CoT) training with native chat templates.
"""

import re
import os
import json
import zipfile
import pandas as pd
from datasets import Dataset as HFDataset


# ---------------------------------------------------------------------------
# Task detection (used for analysis / reporting)
# ---------------------------------------------------------------------------

TASK_PATTERNS = {
    "bit_manipulation": "bit manipulation rule",
    "encryption":       "encryption rules are used on text",
    "unit_conversion":  "unit conversion is applied",
    "gravity":          "gravitational constant has been secretly changed",
    "roman":            "secretly converted into a different numeral system",
    "equation":         "transformation rules is applied to equations",
}

def detect_task(prompt: str) -> str:
    prompt_lower = prompt.lower()
    for task, pattern in TASK_PATTERNS.items():
        if pattern in prompt_lower:
            return task
    return "unknown"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_BS = chr(92)  # backslash — avoids platform-dependent \\b escape issues
PROMPT_SUFFIX = f'\nPlease put your final answer inside `{_BS}boxed{{}}`. For example: `{_BS}boxed{{your answer}}`'
BASE_MODEL_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


# ---------------------------------------------------------------------------
# Dataset building (full CoT)
# ---------------------------------------------------------------------------

_TRAIL_BOXED_RE = re.compile(r'\\boxed\{[^{}]*\}\s*$')


def _clean_cot(cot: str) -> str:
    """Strip boilerplate ending from generated CoT.

    Tong's CoTs end with boilerplate like 'I will now return the answer …
    \\boxed{ANSWER}'. Haiku-generated CoTs end with a bare '\\boxed{ANSWER}'.
    Either way, build_sft_dataset re-appends an authoritative \\boxed{} from
    the ground-truth answer column, so the trailing one in the CoT must be
    stripped to avoid duplicate boxed answers in the assistant target.
    """
    # Truncate at boilerplate ending (search from end).
    # Note: "I will put my final answer" appears at the BEGINNING of CoTs
    # (preamble) and must NOT be used as a truncation marker.
    for marker in ["I will now return the answer", "I will now return my answer"]:
        idx = cot.rfind(marker)
        if idx >= 0:
            cot = cot[:idx]
            break
    idx = cot.rfind("</think>")
    if idx >= 0:
        cot = cot[:idx]
    cot = cot.rstrip()
    # Strip a trailing `\boxed{...}` (and any whitespace before it) so the
    # only boxed answer is the one appended by build_sft_dataset.
    cot = _TRAIL_BOXED_RE.sub("", cot).rstrip()
    return cot


def build_sft_dataset(csv_path: str, seed: int = 123) -> HFDataset:
    """Read CoT CSV and build a HuggingFace Dataset with 'messages' column.

    Expected CSV columns: id, prompt, answer, type, generated_cot.
    Each record becomes a two-turn conversation:
      user: prompt + PROMPT_SUFFIX
      assistant: cleaned_cot + '</think>\\n\\boxed{answer}'

    Deduplicates by ID and cleans CoT by truncating at boilerplate
    boundaries so the ground-truth answer is always authoritative.
    """
    df = pd.read_csv(csv_path)
    print(f"[data] Loaded {len(df)} rows from {csv_path}")

    n_before = len(df)
    df = df.drop_duplicates(subset="id", keep="first")
    n_dupes = n_before - len(df)
    if n_dupes:
        print(f"[data] Removed {n_dupes} duplicate IDs ({len(df)} unique)")

    if "type" in df.columns:
        print(df["type"].value_counts())

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    boxed_answer_fmt = _BS + "boxed{%s}"  # safe \boxed{answer}

    records = []
    skipped = 0
    for _, row in df.iterrows():
        prompt = str(row["prompt"])
        answer = str(row["answer"])
        cot = str(row.get("generated_cot", ""))
        if not cot or cot == "nan" or len(cot.strip()) < 5:
            skipped += 1
            continue
        cot_cleaned = _clean_cot(cot)
        if len(cot_cleaned.strip()) < 5:
            skipped += 1
            continue
        boxed = boxed_answer_fmt % answer
        records.append({"messages": [
            {"role": "user",      "content": prompt + PROMPT_SUFFIX},
            {"role": "assistant", "content": cot_cleaned + "\n</think>\n" + boxed},
        ]})

    dataset = HFDataset.from_list(records)
    print(f"[data] SFT records: {len(records)}  skipped: {skipped}")
    return dataset


def apply_chat_template(dataset: HFDataset, tokenizer) -> HFDataset:
    """Apply the tokenizer's native chat template to the dataset.

    Uses enable_thinking=True for the Nemotron/Qwen2.5 template which wraps
    assistant reasoning in <think>...</think> blocks. Falls back to the
    standard template if enable_thinking is not supported.

    num_proc=1 is required to prevent TRL pickling crashes.
    """
    def _apply(example):
        try:
            text = tokenizer.apply_chat_template(
                example["messages"], tokenize=False,
                add_generation_prompt=False, enable_thinking=True,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                example["messages"], tokenize=False,
                add_generation_prompt=False,
            )
        return {"text": text}

    dataset = dataset.map(_apply, num_proc=1, desc="Chat template")
    dataset = dataset.remove_columns(["messages"])
    print(f"[data] Sample:\n{dataset[0]['text'][:300]}\n...")
    return dataset


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str:
    """Extract content from \\boxed{...}; fallback to last non-empty line."""
    match = re.search(r'\\boxed\{([^}]+)\}', text)
    if match:
        return match.group(1).strip()
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------------------
# Submission packaging
# ---------------------------------------------------------------------------

def package_submission(adapter_dir: str, output_dir: str,
                       base_model_name: str = BASE_MODEL_NAME) -> str:
    """Package adapter files into submission.zip.

    Post-processes adapter_config.json to set the correct base model name
    for vLLM evaluation.
    """
    submission_dir = os.path.join(output_dir, "submission_adapter")
    os.makedirs(submission_dir, exist_ok=True)
    required_files = ["adapter_config.json", "adapter_model.safetensors"]

    for fname in required_files:
        src = os.path.join(adapter_dir, fname)
        dst = os.path.join(submission_dir, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing after training: {src}")
        import shutil
        shutil.copy2(src, dst)

    cfg_path = os.path.join(submission_dir, "adapter_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg["base_model_name_or_path"] = base_model_name
    cfg["inference_mode"] = True
    cfg["lora_dropout"] = 0.0
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    zip_path = os.path.join(output_dir, "submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in required_files:
            zf.write(os.path.join(submission_dir, fname), fname)

    with zipfile.ZipFile(zip_path) as zf:
        contents = zf.namelist()
    assert "adapter_config.json" in contents, "MISSING adapter_config.json"
    assert "adapter_model.safetensors" in contents, "MISSING adapter_model.safetensors"

    print(f"[submission] submission.zip: {os.path.getsize(zip_path)/1024/1024:.1f} MB")
    print(f"[submission] Contents: {contents}")
    return zip_path
