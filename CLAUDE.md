# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A Kaggle competition solution for the [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge). The goal is to fine-tune Nemotron-3-Nano-30B with a LoRA adapter (rank ≤ 32) to improve reasoning accuracy on logic puzzles. Organizers run vLLM inference on your submitted adapter — no local inference step is needed.

Current best score: **0.84** (sixth submission).

## Full Pipeline

### Step 1 — Train (`main.py` / training kernel)

Training uses Unsloth + TRL for full Chain-of-Thought (CoT) SFT on Tong Hui Kang's dataset.

```bash
# 1. Push updated source code as a dataset (MUST do this before pushing kernel)
kaggle datasets version -p src/ -m "describe change"

# 2. Push and run the training kernel (--accelerator flag is REQUIRED, cannot be set in metadata)
kaggle kernels push -p . --accelerator NvidiaRtxPro6000

# 3. Monitor status
kaggle kernels status tranbadat/nemotron-lora-sft

# 4. Download outputs (~1.5-2 hours runtime)
kaggle kernels output tranbadat/nemotron-lora-sft -p ./outputs/

# 5. Submit outputs/submission.zip on the competition page
```

**Always push the dataset (`src/`) before pushing the kernel — every time you change code.**

`watch-src.sh` auto-pushes the dataset whenever a file in `src/` changes (run in a separate terminal):
```bash
bash watch-src.sh          # auto-generates commit message from changed filenames
bash watch-src.sh "msg"    # fixed message
```

### Step 2 (Optional) — Generate Own CoT Data (`generate-cot/generate_cot_anthropic.py`)

Uses the Anthropic Claude API to generate reasoning traces. Two modes:

- **`solve`** (default): model solves puzzles independently — only correct answers kept.
- **`explain`**: teacher-forcing — model writes step-by-step reasoning.

```bash
python generate-cot/generate_cot_anthropic.py
python generate-cot/generate_cot_anthropic.py --resume
python generate-cot/generate_cot_anthropic.py --mode explain --model claude-sonnet-4-20250514
```

Requires `ANTHROPIC_API_KEY` in `.env`. Output: `cot_output/train_cot_llm.csv`.

## Architecture

### Entry Point (`main.py`)

Kaggle kernel entry point. Handles environment setup in strict order:
1. **Offline installs** from `mayukh18/nemotron-packages` (unsloth, trl, peft, transformers, etc.)
2. **mamba_ssm + causal_conv1d** wheel installs
3. **ptxas-blackwell permission fix** — copies to `/tmp` and patches Triton
4. **Unsloth import + monkey-patches** — must happen before any src imports
5. **src/ path resolution** — handles flat vs. subfolder Kaggle dataset layout
6. Calls `src.train.run_training()` then `src.data_utils.package_submission()`

### Data Pipeline (`src/data_utils.py`)

**`detect_task(prompt)`** — classifies puzzles into task types by keyword matching.

**`build_sft_dataset(csv_path)`** — reads Tong's CoT CSV (`id, prompt, answer, type, generated_cot`), deduplicates by ID, shuffles, builds messages for full CoT training. Each record:
- User: `prompt + PROMPT_SUFFIX`
- Assistant: `cleaned_cot + "\n</think>\n\boxed{answer}"`
- CoT is cleaned by truncating at boilerplate markers ("I will now return the answer") and `</think>` tags, so the ground-truth answer appended at the end is the only authoritative answer.
- Deduplication reduces 7,830 rows to 6,171 unique problems.

**`apply_chat_template(dataset, tokenizer)`** — uses the tokenizer's native `apply_chat_template(enable_thinking=True)` to format messages with `<think>` blocks.

**`extract_boxed(text)`** — extracts `\boxed{...}` content; falls back to last non-empty line.

**`package_submission(adapter_dir, output_dir)`** — zips adapter files, post-processes `adapter_config.json` to set `base_model_name_or_path` to the HuggingFace model name.

### Training (`src/train.py`)

Unsloth LoRA SFT with improvements over the 0.81 baseline:
- **Unsloth** `FastLanguageModel` for model loading and LoRA application
- LoRA rank=32, alpha=64 (scaling factor 2.0), dropout=0.0
- Targets: `q/k/v/o_proj` + `in/out_proj` + `up/down_proj` + `lm_head`
- Full CoT training with native chat template (`enable_thinking=True`)
- batch=1, grad_accum=64, lr=2e-4, cosine scheduler, 5 warmup steps
- adam_beta2=0.95, weight_decay=0.01, max_grad_norm=1.0
- NEFTune noise alpha=5.0 for regularization
- max_seq_len=8192, bf16, Unsloth gradient checkpointing
- Checkpoint at step 48 (adapter-only, no optimizer states) for crash recovery

### Inference (`src/inference.py`)

Not used in the submission workflow (organizers run vLLM). Available for local evaluation.

### CoT Generation (`generate-cot/generate_cot_anthropic.py`)

Local script using Anthropic Claude API with async concurrency. Quality-filters by matching answers (~60% match rate with Haiku).

## Kaggle Environment Gotchas

- **`--accelerator NvidiaRtxPro6000`** must be passed as a CLI flag on `kaggle kernels push` — it cannot be set in `kernel-metadata.json`.
- **`enable_internet: false`** in `kernel-metadata.json` — required for RTX Pro 6000, do not change.
- **Unsloth must be imported before src modules** — it patches HuggingFace transformers on import. `main.py` handles this ordering.
- **Unsloth monkey-patches** (`fix_untrained_tokens`, `fix_zero_training_loss`) must be disabled to prevent meta-tensor crashes.
- **`dataset_num_proc=1`** and **`dataloader_num_workers=0`** are required crash fixes.

## Key Constraints

- **LoRA rank ≤ 32** (using rank=32, the maximum allowed)
- **1 epoch max** — training takes ~1.5 hours for 9500 rows
- **No 4-bit in training** — use bf16 for the Blackwell GPU
- **Submission format**: `submission.zip` containing `adapter_config.json` + `adapter_model.safetensors`
- **Evaluation**: vLLM with temperature=0.0, max_tokens=7680, extracts `\boxed{}` answers, scores by exact match or numerical tolerance

## Dataset Sources (kernel-metadata.json)

- `tranbadat/nemotron-src` — source code (this `src/` directory)
- `dgxchen/nemotron-cot-tong` — Tong Hui Kang's CoT dataset (9500 rows)
- `mayukh18/nemotron-packages` — offline wheels for Unsloth, TRL, PEFT, etc.
- `ryanholbrook/nvidia-utility-script` — ptxas-blackwell binary for Triton
- `metric/nemotron-3-nano-30b-a3b-bf16` — base model (Kaggle Models)
