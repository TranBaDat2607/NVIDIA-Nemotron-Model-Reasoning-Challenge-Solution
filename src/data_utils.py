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

PROMPT_SUFFIX = '\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`'
BASE_MODEL_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


# ---------------------------------------------------------------------------
# Dataset building (full CoT)
# ---------------------------------------------------------------------------

def build_sft_dataset(csv_path: str, seed: int = 123) -> HFDataset:
    """Read CoT CSV and build a HuggingFace Dataset with 'messages' column.

    Expected CSV columns: id, prompt, answer, type, generated_cot.
    Each record becomes a two-turn conversation:
      user: prompt + PROMPT_SUFFIX
      assistant: cleaned_cot + '</think>\\n\\boxed{answer}'

    The CoT is cleaned by removing any existing \\boxed{} patterns so the
    ground-truth answer is always the authoritative final answer.
    """
    df = pd.read_csv(csv_path)
    print(f"[data] Loaded {len(df)} rows from {csv_path}")
    if "type" in df.columns:
        print(df["type"].value_counts())

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    records = []
    skipped = 0
    for _, row in df.iterrows():
        prompt = str(row["prompt"])
        answer = str(row["answer"])
        cot = str(row.get("generated_cot", ""))
        if not cot or cot == "nan" or len(cot.strip()) < 5:
            skipped += 1
            continue
        cot_cleaned = re.sub(r'\\boxed\{[^}]*\}', '', cot).rstrip()
        records.append({"messages": [
            {"role": "user",      "content": prompt + PROMPT_SUFFIX},
            {"role": "assistant", "content": cot_cleaned + f"\n</think>\n\\boxed{{{answer}}}"},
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
