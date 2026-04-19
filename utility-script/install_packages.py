"""
Utility script: installs missing packages into /kaggle/working.
Runs before the main kernel. Chained after ryanholbrook/nvidia-utility-script.
"""
import subprocess

# Most packages via uv (fast). cutlass via pip (uv misresolves the version).
uv_packages = [
    # Do NOT install transformers — Ryan's version is the compatible one for Nemotron.
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
]

for pkg in uv_packages:
    print(f"[utility] Installing {pkg} ...")
    result = subprocess.run(
        f'uv pip install --target=/kaggle/working --system "{pkg}"',
        shell=True,
    )
    if result.returncode != 0:
        print(f"[utility] WARNING: {pkg} failed (rc={result.returncode})")
    else:
        print(f"[utility] {pkg} OK.")

# cutlass is handled via a sys.modules stub in main.py — no install needed.

print("[utility] Done.")
