# -*- coding: utf-8 -*-
"""
Nemotron LoRA SFT — Kaggle Kernel Entry Point
==============================================
Environment setup must happen before any ML imports.
Order: installs -> Unsloth import -> monkey-patches -> src imports -> training.

Crash fixes from the proven 0.81 baseline:
  1. dataset_num_proc=1  (prevents TRL pickling ConfigModuleInstance)
  2. dataloader_num_workers=0  (prevents forking crash)
  3. Unsloth monkey-patch  (prevents meta-tensor crash)
"""

import os, sys, glob, subprocess, site, importlib, time, threading
os.environ["PYTHONIOENCODING"]       = "utf-8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]= "expandable_segments:True"

# ============================================================
# GLOBAL TIMEOUT — Kaggle GPU kernels have a 9-hour limit.
# Kill the process at 8h so there's time to save + zip adapter.
# ============================================================
KAGGLE_TIMEOUT_HOURS = 8.0
_start_time = time.time()

def _timeout_watchdog():
    """Background thread: gracefully interrupts training if wall-clock time exceeds limit.

    Sends SIGINT so the HuggingFace Trainer saves a checkpoint before stopping.
    Falls back to os._exit if SIGINT doesn't work within 60s.
    """
    import signal
    time.sleep(KAGGLE_TIMEOUT_HOURS * 3600)
    elapsed = (time.time() - _start_time) / 3600
    print(f"\n[TIMEOUT] {elapsed:.1f}h elapsed — exceeds {KAGGLE_TIMEOUT_HOURS}h limit. "
          f"Sending graceful interrupt...")
    try:
        os.kill(os.getpid(), signal.SIGINT)
    except Exception:
        os._exit(1)
    # Hard exit if graceful shutdown doesn't complete in 60s
    time.sleep(60)
    print("[TIMEOUT] Graceful shutdown timed out. Hard exit.")
    os._exit(1)

_watchdog = threading.Thread(target=_timeout_watchdog, daemon=True)
_watchdog.start()
print(f"Timeout watchdog started: will kill process after {KAGGLE_TIMEOUT_HOURS}h")

# Debug: print Kaggle input layout so we can see mount paths
if os.path.isdir("/kaggle/input"):
    print("=== /kaggle/input/ contents ===")
    for entry in sorted(os.listdir("/kaggle/input")):
        full = os.path.join("/kaggle/input", entry)
        if os.path.isdir(full):
            sub = os.listdir(full)[:10]
            print(f"  {entry}/ -> {sub}")
        else:
            print(f"  {entry}")
    print("===============================")

# ============================================================
# 1. INSTALLS — must happen before any ML imports
# ============================================================
import shutil, stat

# Triton wheel
candidates = glob.glob("/kaggle/input/**/*triton*.whl", recursive=True)
if candidates:
    target = "/kaggle/working/pydeps"
    os.makedirs(target, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install",
                    "--no-deps", "--target", target,
                    "--upgrade", "--ignore-installed", candidates[0]], check=True)
    if target not in sys.path:
        sys.path.insert(0, target)
    site.addsitedir(target)

# Offline packages: unsloth, trl, peft, transformers, etc.
# Kaggle mounts datasets at /kaggle/input/<title>/ (via kernels push)
# or /kaggle/input/datasets/<owner>/<title>/ (via notebook UI). Try both.
packages_candidates = [
    "/kaggle/input/nemotron-packages/packages",
    "/kaggle/input/datasets/mayukh18/nemotron-packages/packages",
]
packages_dir = next((p for p in packages_candidates if os.path.isdir(p)), None)
if not packages_dir:
    raise FileNotFoundError(f"nemotron-packages not found at: {packages_candidates}")
print(f"Packages dir: {packages_dir}")
# Install to a writable target dir — the kernel source dirs are read-only
pydeps = "/kaggle/working/pydeps"
os.makedirs(pydeps, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "--no-index", "--find-links", packages_dir,
                "--target", pydeps, "--upgrade", "--ignore-installed",
                "unsloth", "trl", "peft", "transformers",
                "datasets", "accelerate", "bitsandbytes"], check=True)
if pydeps not in sys.path:
    sys.path.insert(0, pydeps)
site.addsitedir(pydeps)

# mamba_ssm + causal_conv1d
for pattern in ("mamba_ssm-*.whl", "causal*conv1d*.whl"):
    wheels = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install",
                        "--no-index", "--no-deps",
                        "--target", pydeps, "--upgrade", "--ignore-installed",
                        wheels[-1]], check=True)

# ptxas-blackwell permission fix
ptxas_src = '/kaggle/usr/lib/notebooks/ryanholbrook/nvidia_utility_script/triton/backends/nvidia/bin/ptxas-blackwell'
ptxas_dst = '/tmp/ptxas-blackwell'
if os.path.exists(ptxas_src) and not os.path.exists(ptxas_dst):
    shutil.copy2(ptxas_src, ptxas_dst)
    os.chmod(ptxas_dst, os.stat(ptxas_dst).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    dst_bin = '/tmp/triton_nvidia_bin'
    shutil.copytree(os.path.dirname(ptxas_src), dst_bin, dirs_exist_ok=True)
    for f in os.listdir(dst_bin):
        fp = os.path.join(dst_bin, f)
        if os.path.isfile(fp):
            os.chmod(fp, os.stat(fp).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    import triton.backends.nvidia as nv_backend
    nv_backend.__file__ = os.path.join(dst_bin, '..', '__init__.py')
    os.environ['TRITON_PTXAS_BLACKWELL_PATH'] = ptxas_dst
    os.environ['TRITON_PTXAS_PATH']           = ptxas_dst
import triton.backends.nvidia.compiler as nv_compiler
nv_compiler.get_ptxas_version = lambda arch: '12.0'
importlib.invalidate_caches()
print("Environment ready.")

# ============================================================
# 2. UNSLOTH FIRST — then all other imports
# ============================================================
import torch
from unsloth import FastLanguageModel

# Crash fix: monkey-patch after unsloth import
try:
    import unsloth_zoo.tokenizer_utils
    import unsloth_zoo.training_utils
    unsloth_zoo.tokenizer_utils.fix_untrained_tokens  = lambda *a, **k: None
    unsloth_zoo.training_utils.fix_zero_training_loss = lambda *a, **k: None
    print("Unsloth patches applied.")
except Exception as e:
    print(f"Patch skipped (safe): {e}")

print(f"PyTorch: {torch.__version__}")
print(f"GPU:     {torch.cuda.get_device_name(0)}")
print(f"VRAM:    {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
import transformers as _tf, trl as _trl, peft as _peft
print(f"transformers={_tf.__version__}  trl={_trl.__version__}  peft={_peft.__version__}")

# ============================================================
# 3. RESOLVE src/ PATH
# ============================================================
# Kaggle mounts datasets at /kaggle/input/<title>/ (kernels push)
# or /kaggle/input/datasets/<owner>/<title>/ (notebook UI).
# The src files could be flat (train.py at root) or nested (src/train.py).
src_candidates = [
    "/kaggle/input/nemotron-src/src",
    "/kaggle/input/nemotron-src",
    "/kaggle/input/datasets/tranbadat/nemotron-src/src",
    "/kaggle/input/datasets/tranbadat/nemotron-src",
]
for candidate in src_candidates:
    if os.path.isfile(os.path.join(candidate, "train.py")):
        if candidate.endswith("/src"):
            # Nested layout: add parent so "from src.train import ..." works
            parent = os.path.dirname(candidate)
            if parent not in sys.path:
                sys.path.insert(0, parent)
        else:
            # Flat layout: train.py at dataset root (read-only).
            # Create a virtual src/ package in writable /kaggle/working/
            src_pkg = "/kaggle/working/_src_pkg/src"
            os.makedirs(src_pkg, exist_ok=True)
            for f in glob.glob(os.path.join(candidate, "*.py")):
                dst = os.path.join(src_pkg, os.path.basename(f))
                if not os.path.exists(dst):
                    os.symlink(f, dst)
            init_path = os.path.join(src_pkg, "__init__.py")
            if not os.path.exists(init_path):
                open(init_path, "w").close()
            parent = "/kaggle/working/_src_pkg"
            if parent not in sys.path:
                sys.path.insert(0, parent)
        print(f"src/ resolved: {candidate}")
        break
else:
    print("WARNING: Could not find src/ in Kaggle input. Using CWD.")

# ============================================================
# 4. PATHS
# ============================================================
MODEL_PATH = "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
OUTPUT_DIR = "/kaggle/working/sft_adapter"

# Dataset candidates — try both filenames and both mount conventions.
# Order matters: highest-quality CoT source first.
DATASET_CANDIDATES = [
    "/kaggle/input/nemotron-cot-generated/train_cot_union.csv",
    "/kaggle/input/datasets/tranbadat/nemotron-cot-generated/train_cot_union.csv",
    "/kaggle/input/nemotron-cot-generated/train_cot_haiku45.csv",
    "/kaggle/input/datasets/tranbadat/nemotron-cot-generated/train_cot_haiku45.csv",
    "/kaggle/input/nemotron-cot-tong/train_split_with_cot.csv",
    "/kaggle/input/nemotron-cot-tong/problem_ids_matched.csv",
    "/kaggle/input/datasets/dgxchen/nemotron-cot-tong/train_split_with_cot.csv",
    "/kaggle/input/datasets/dgxchen/nemotron-cot-tong/problem_ids_matched.csv",
    "/kaggle/input/nemotron-cot-generated/problem_ids_matched.csv",
    "/kaggle/input/datasets/tranbadat/nemotron-cot-generated/problem_ids_matched.csv",
]

dataset_path = next((p for p in DATASET_CANDIDATES if os.path.exists(p)), None)
if not dataset_path:
    raise FileNotFoundError(
        f"Dataset not found at any of: {DATASET_CANDIDATES}\n"
        "Add dgxchen/nemotron-cot-tong as an input dataset."
    )
print(f"Dataset: {dataset_path}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 5. TRAIN (with checkpoint fallback)
# ============================================================
from src.train import run_training

def _find_latest_checkpoint(sft_output_dir):
    """Scan for the latest checkpoint-* directory and return its path."""
    if not os.path.isdir(sft_output_dir):
        return None
    checkpoints = sorted(
        [d for d in os.listdir(sft_output_dir) if d.startswith("checkpoint-")],
        key=lambda d: int(d.split("-")[-1]),
    )
    if checkpoints:
        return os.path.join(sft_output_dir, checkpoints[-1])
    return None

adapter_dir = None
try:
    adapter_dir = run_training(
        model_path = MODEL_PATH,
        train_csv  = dataset_path,
        output_dir = OUTPUT_DIR,
    )
except (KeyboardInterrupt, SystemExit) as e:
    print(f"\n[main] Training interrupted ({type(e).__name__}). Checking for checkpoints...")
except Exception as e:
    print(f"\n[main] Training failed ({e}). Checking for checkpoints...")

# Fallback: use latest checkpoint if final adapter wasn't saved
sft_output_dir = os.path.join(OUTPUT_DIR, "sft_output")
expected_adapter = os.path.join(OUTPUT_DIR, "lora_adapter", "adapter_model.safetensors")

if adapter_dir and os.path.isfile(expected_adapter):
    print(f"[main] Using final adapter: {adapter_dir}")
else:
    ckpt = _find_latest_checkpoint(sft_output_dir)
    if ckpt:
        print(f"[main] Final adapter missing — falling back to checkpoint: {ckpt}")
        adapter_dir = ckpt
    else:
        raise RuntimeError("No adapter or checkpoint found. Training produced no output.")

# ============================================================
# 6. FREE DISK SPACE BEFORE PACKAGING
# ============================================================
# The working disk (~20GB) fills up with pydeps, trainer output, and cache.
# Delete everything except the adapter directory before creating submission.zip.
import gc

# Free GPU/CPU memory
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Delete bulky directories that are no longer needed (but keep the adapter!)
for cleanup_dir in [
    "/kaggle/working/pydeps",                    # installed packages
    "/kaggle/working/_src_pkg",                  # symlinked source
]:
    if os.path.isdir(cleanup_dir):
        shutil.rmtree(cleanup_dir, ignore_errors=True)
        print(f"[cleanup] Removed {cleanup_dir}")

# Clean up checkpoints EXCEPT the one we're using as adapter
if os.path.isdir(sft_output_dir):
    for entry in os.listdir(sft_output_dir):
        entry_path = os.path.join(sft_output_dir, entry)
        if entry_path == adapter_dir:
            continue  # keep the checkpoint we're using
        if os.path.isdir(entry_path):
            shutil.rmtree(entry_path, ignore_errors=True)
        elif os.path.isfile(entry_path):
            os.remove(entry_path)
    print(f"[cleanup] Cleaned sft_output (kept {os.path.basename(adapter_dir) if adapter_dir else 'none'})")

# Show available space
try:
    st = os.statvfs("/kaggle/working")
    free_gb = (st.f_bavail * st.f_frsize) / 1024**3
    print(f"[cleanup] Free disk space: {free_gb:.1f} GB")
except Exception:
    pass

# ============================================================
# 7. PACKAGE SUBMISSION
# ============================================================
from src.data_utils import package_submission

zip_path = package_submission(adapter_dir, "/kaggle/working")
print(f"\nReady to submit: {zip_path}")
