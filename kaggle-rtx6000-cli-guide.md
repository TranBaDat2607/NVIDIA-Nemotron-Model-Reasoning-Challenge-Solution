# Running This Repo on Kaggle RTX Pro 6000

## Prerequisites

**Kaggle CLI from GitHub** (PyPI version lacks `--accelerator`):
```bash
pip install git+https://github.com/Kaggle/kaggle-api.git
kaggle --version  # must be >= 2.0.0
```

**API key:** kaggle.com → Settings → API → Create New Token → save to `~/.config/kaggle/kaggle.json`

---

## How It Works

Two pieces must exist on Kaggle:

| Piece | What | Push command |
|---|---|---|
| `tranbadat/nemotron-src` | Source code (`src/`) as a Dataset | `kaggle datasets version -p src/` |
| `tranbadat/nemotron-lora-sft` | Training kernel (`main.py`) | `kaggle kernels push -p .` |

**Push the dataset first, then the kernel — every time you change code.**

---

## Auto-Push on File Change

Run `watch-src.sh` in a separate terminal to automatically push a new dataset version whenever you save a file in `src/`:

```bash
# Auto-generates commit message from changed filenames
bash watch-src.sh

# Or with a fixed message
bash watch-src.sh "describe your change"
```

Press `Ctrl+C` to stop. After it pushes the dataset, manually push the kernel as usual:

```bash
kaggle kernels push -p . --accelerator NvidiaRtxPro6000
```

---

## Full Workflow

```bash
# 1. Push updated source code
kaggle datasets version -p src/ -m "describe change"

# 2. Run training on RTX Pro 6000
kaggle kernels push -p . --accelerator NvidiaRtxPro6000

# 3. Monitor (or click the URL the CLI prints)
kaggle kernels status tranbadat/nemotron-lora-sft

# 4. Download outputs when complete (~3-4 hours)
kaggle kernels output tranbadat/nemotron-lora-sft -p ./outputs/

# 5. Submit outputs/submission.zip on the competition page
```

---

## If the Run Is Killed Early

Checkpoints save every 50 steps. Find the latest one in the outputs:

```bash
ls outputs/checkpoints/   # e.g. checkpoint-150
cd outputs/checkpoints/checkpoint-150
zip submission.zip adapter_config.json adapter_model.safetensors
```

Submit that zip.

---

## Key Notes

- **No inference step** — organizers run vLLM on your adapter. `submission.zip` only needs `adapter_config.json` + `adapter_model.safetensors`.
- **No 4-bit quantization** — bitsandbytes has a shape bug on Blackwell GPU. Model loads in bf16 (~60 GB VRAM).
- **mamba3 stub** — `main.py` stubs `mamba_ssm.modules.mamba3` before any import to avoid a CUTLASS dependency error. Do not remove it.
- **1 epoch only** — 3 epochs takes ~17 hours, exceeding Kaggle's 9-hour limit. 1 epoch finishes in ~3–4 hours.
- **`enable_internet: false`** — required for RTX Pro 6000. Do not change.
