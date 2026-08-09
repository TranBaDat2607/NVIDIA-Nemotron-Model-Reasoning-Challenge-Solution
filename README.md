# NVIDIA Nemotron Model Reasoning Challenge — LoRA Solution

A Kaggle competition solution for the [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge).

The task: fine-tune **Nemotron-3-Nano-30B** with a LoRA adapter (rank ≤ 32) so it solves logic puzzles — bit manipulation, algebraic reasoning, pattern transformation, and text encoding — more accurately. Competition organizers run vLLM inference on the submitted adapter, so this repo contains **no inference step**; it trains an adapter and packages it as `submission.zip`.

**Current best score: 0.84** (sixth submission; the earlier full-CoT baseline scored 0.81).

---

## Approach

Full **Chain-of-Thought SFT** on [Tong Hui Kang's CoT dataset](https://www.kaggle.com/datasets/dgxchen/nemotron-cot-tong) (9,500 rows), trained with Unsloth + TRL:

- Each training example is a two-turn conversation rendered through the tokenizer's **native chat template** with `enable_thinking=True`, so the model learns to reason inside `<think>` blocks and finish with `\boxed{answer}`.
- The generated CoT is **truncated at boilerplate markers** (`"I will now return the answer"`, trailing `</think>`) and the ground-truth answer is appended, so exactly one authoritative answer appears at the end of each target.
- Rows are **deduplicated by ID** — 7,830 → ~6,171 unique problems — which removes repeated gradient signal from the same puzzle.

Key changes that took the score from 0.81 → 0.84: CoT truncation instead of fragile regex cleaning, deduplication, a cosine schedule with warmup, gradient clipping + weight decay + NEFTune, and `lora_alpha=64` (scaling factor 2.0).

### Training configuration

| Setting | Value |
|---|---|
| LoRA rank / alpha / dropout | 32 / 64 / 0.0 |
| Target modules | `q,k,v,o_proj`, `in,out_proj`, `up,down_proj`, `lm_head` |
| Sequence length | 8192 |
| Batch × grad accum | 1 × 64 |
| LR / scheduler / warmup | 2e-4 / cosine / 5 steps |
| Optimizer | AdamW, β₂ = 0.95, weight decay 0.01, max grad norm 1.0 |
| Regularization | NEFTune noise α = 5.0 |
| Precision | bf16 (no 4-bit — bitsandbytes has a shape bug on Blackwell) |
| Epochs | 1 (~1.5–2 h on RTX Pro 6000) |

---

## Repository Layout

```
main.py                        Kaggle kernel entry point (env setup → train → package)
src/
  train.py                     Unsloth LoRA SFT training loop
  data_utils.py                Dataset building, CoT cleaning, submission packaging
  inference.py                 Local evaluation only — not used for submission
generate-cot/
  generate_cot_anthropic.py    Optional: generate your own CoT traces via Claude API
test/                          Ad-hoc inspection scripts (run manually, not pytest)
notebooks/data_exploring.ipynb Dataset exploration
utility-script/                Kaggle utility kernel that downloads offline wheels
kernel-metadata.json           Training kernel config
dataset-metadata.json          Source-code dataset config
watch-src.sh                   Auto-push src/ to Kaggle on file change
```

---

## Prerequisites

The Kaggle CLI must come from GitHub — the PyPI build lacks the `--accelerator` flag:

```bash
pip install git+https://github.com/Kaggle/kaggle-api.git
kaggle --version   # must be >= 2.0.0
```

API key: kaggle.com → Settings → API → Create New Token → save to `~/.config/kaggle/kaggle.json`.

Local Python deps (only needed for the CoT generation script and helper scripts):

```bash
pip install -r requirements.txt
```

---

## Training Workflow

Two artifacts live on Kaggle and must stay in sync:

| Piece | What | Push command |
|---|---|---|
| `tranbadat/nemotron-src` | `src/` as a Dataset | `kaggle datasets version -p src/` |
| `tranbadat/nemotron-lora-sft` | `main.py` as a Kernel | `kaggle kernels push -p .` |

**Push the dataset before the kernel — every time you change code.** The kernel imports `src/` from the mounted dataset, not from the kernel file itself, so a kernel push alone will run stale code.

```bash
# 1. Push updated source code
kaggle datasets version -p src/ -m "describe change"

# 2. Push and run the training kernel
#    --accelerator is REQUIRED as a CLI flag; it cannot be set in kernel-metadata.json
kaggle kernels push -p . --accelerator NvidiaRtxPro6000

# 3. Monitor
kaggle kernels status tranbadat/nemotron-lora-sft

# 4. Download outputs when complete (~1.5-2 h)
kaggle kernels output tranbadat/nemotron-lora-sft -p ./outputs/

# 5. Submit outputs/submission.zip on the competition page
```

### Auto-push on save

Run in a separate terminal to push a new dataset version whenever a file under `src/` changes:

```bash
bash watch-src.sh          # commit message generated from changed filenames
bash watch-src.sh "msg"    # fixed message
```

It only pushes the dataset — push the kernel yourself afterwards.

### If the run is killed early

`main.py` saves one adapter-only checkpoint at step 48 and falls back to the latest `checkpoint-*` directory if the final save never happens, so an interrupted run still produces a valid `submission.zip`. To build one by hand from a downloaded checkpoint:

```bash
cd outputs/sft_output/checkpoint-48
zip submission.zip adapter_config.json adapter_model.safetensors
```

---

## Optional: Generate Your Own CoT Data

`generate-cot/generate_cot_anthropic.py` produces reasoning traces with the Anthropic Claude API (async, with checkpointing and retry/backoff). Two modes:

- **`solve`** (default) — the model solves each puzzle unaided; only rows whose answer matches ground truth are kept. Doubles as a quality filter (~60% match rate with Haiku).
- **`explain`** — teacher forcing: the model receives the correct answer and writes the step-by-step reasoning that leads to it. Intended for full-CoT training data.

```bash
python generate-cot/generate_cot_anthropic.py
python generate-cot/generate_cot_anthropic.py --resume
python generate-cot/generate_cot_anthropic.py --limit 100
python generate-cot/generate_cot_anthropic.py --mode explain --model claude-sonnet-4-20250514
```

Requires `ANTHROPIC_API_KEY` in `.env`, and `data_local/train.csv` as input. Output lands in `cot_output/train_cot_llm.csv`.

---

## Kaggle Environment Notes

These are hard-won constraints — changing them tends to break the run:

- **`--accelerator NvidiaRtxPro6000`** must be a CLI flag on `kaggle kernels push`; `kernel-metadata.json` ignores it.
- **`enable_internet: false`** is required for RTX Pro 6000. All packages install offline from the `mayukh18/nemotron-packages` dataset.
- **Unsloth must be imported before anything in `src/`** — it patches HuggingFace transformers at import time. `main.py` enforces this ordering.
- **Two Unsloth monkey-patches** (`fix_untrained_tokens`, `fix_zero_training_loss`) are disabled to avoid a meta-tensor crash.
- **`dataset_num_proc=1`** (TRL pickling crash) and **`dataloader_num_workers=0`** (fork crash) are required.
- **ptxas-blackwell** is copied to `/tmp` and chmod'd executable, with Triton's version check stubbed — the Kaggle-mounted copy is not executable in place.
- **A watchdog thread** interrupts training at 8 h (Kaggle's limit is 9 h) so there is time to save and zip the adapter.
- **Disk cleanup** runs before packaging: the ~20 GB working disk fills with wheels, checkpoints, and cache, so `main.py` deletes everything but the adapter first.

### Kaggle data sources

| Source | Purpose |
|---|---|
| `tranbadat/nemotron-src` | This repo's `src/` directory |
| `dgxchen/nemotron-cot-tong` | Tong Hui Kang's CoT dataset (9,500 rows) |
| `mayukh18/nemotron-packages` | Offline wheels: Unsloth, TRL, PEFT, transformers, … |
| `ryanholbrook/nvidia-utility-script` | ptxas-blackwell binary for Triton |
| `metric/nemotron-3-nano-30b-a3b-bf16` | Base model (Kaggle Models) |

---

## Submission Format & Scoring

`submission.zip` contains exactly two files at the archive root:

```
adapter_config.json
adapter_model.safetensors
```

`package_submission()` rewrites `adapter_config.json` to set `base_model_name_or_path` to `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, set `inference_mode: true`, and zero out `lora_dropout`, then verifies both files are present in the zip.

Evaluation runs under vLLM at temperature 0.0, top-p 1.0, `max_tokens=7680`, `max_model_len=8192`, max LoRA rank 32. The scorer extracts `\boxed{...}` (falling back to heuristics such as the last numeric value) and counts a prediction correct on exact string match or within numerical tolerance. Final metric is accuracy.
