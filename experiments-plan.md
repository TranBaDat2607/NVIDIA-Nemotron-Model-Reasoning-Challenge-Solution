# Experiments Plan — Beyond 0.84

This file tracks the remaining single-variable experiments after **Submission A** (drop `lm_head` + disable NEFTune, bundled). Each row in the table is one Kaggle submission; the per-submission detail sections give the exact `src/train.py` diff and verification steps.

**Iteration cost:** ~5 hours per Kaggle run (training only — plus ~30 min for kernel boot, install, save, zip, submit). Plan accordingly.

**Hard wall:** Kaggle GPU kernels die at 9h; the in-repo watchdog (`main.py`) interrupts at 8h to leave save margin. Anything that pushes training past ~7.5h is risky.

---

## Submission table

| # | Lever                                       | Expected gain | Risk     | File / line                  | Wall-clock vs baseline | Result              |
|---|---------------------------------------------|---------------|----------|------------------------------|------------------------|---------------------|
| A | Drop `lm_head` + disable NEFTune (bundle)   | +0.8 to +2.5  | Low      | `src/train.py:30, 119`       | ≈ −5%                  | **0.83 ↓ REVERTED** |
| B | `use_rslora=True`                           | +0.5 to +1.5  | Low-Med  | `src/train.py:66`            | ≈ +0%                  | pending             |
| C | LR 2e-4 → 1e-4                              | +0.3 to +1.0  | Low      | `src/train.py:21`            | ≈ +0%                  | pending             |
| D | `warmup_steps=5` → `warmup_ratio=0.1`       | +0.1 to +0.5  | Very low | `src/train.py:23, 86`        | ≈ +0%                  | pending             |
| E | **Revised:** `max_steps≈125` (~1.3 epochs)  | +0.3 to +1.0  | Med-High | `src/train.py:18`            | ≈ +30%, ~6.5h          | pending             |

**Order:** A → B → C → D → E. Re-evaluate priorities after each result lands; if a submission regresses, revert and skip to the next lever rather than stacking debt.

**Original Submission E (`NUM_EPOCHS=2`, ~10h) is infeasible at 5h baseline** — it would trip the 8h watchdog before saving. The revised E uses fractional epochs via `max_steps`.

---

## Submission A — Result

**LB score: 0.83** (regression from 0.84 baseline). **Reverted.**

Log signals:
- Initial loss 23.58 at epoch 0.1 — abnormally high, suggesting the model struggled without `lm_head` in the adapter or without NEFTune noise to smooth early updates.
- Loss plateaued at ~3.0 from epoch 0.31 onward; barely moved for the final 70% of training (3.6 → 3.1 → 3.0 → 3.0).
- grad_norm healthy (5.5 at step 1, settling to 0.66–1.0) — no explosion, just suboptimal convergence.
- Runtime: 318 min (~5.3h), trainable params 883M (2.72%).

Root cause unknown — bundling the two changes makes it impossible to attribute the regression to `lm_head` removal or NEFTune disabling. Proceed to Submission B (rsLoRA) on the reverted 0.84 config. If time permits, test lm_head and NEFTune individually as post-E isolates.

---

## Submission B — Enable rsLoRA

### Change
`src/train.py`, inside `FastLanguageModel.get_peft_model(...)` (currently lines 57-66):

```python
model = FastLanguageModel.get_peft_model(
    model,
    r                          = LORA_RANK,
    lora_alpha                 = LORA_ALPHA,
    lora_dropout               = LORA_DROPOUT,
    target_modules             = TARGET_MODULES,
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",
    random_state               = SEED,
    use_rslora                 = True,          # NEW
)
```

### Why
Standard LoRA scales updates by `α/r = 64/32 = 2.0`. rsLoRA rescales to `α/√r ≈ 11.3` (Kalajdzievski 2023). At r=32, standard scaling under-utilizes the rank; rsLoRA is now the recommended default for r ≥ 16. "More rank for free" without changing parameter count.

### Verification
- `print_trainable_parameters()` count should be **identical** to Submission A baseline (rsLoRA changes scaling, not parameter count).
- First 3 logged train losses should descend faster than Submission A (steeper early curve).
- Watch for `grad_norm` in the trainer logs — if step-1 grad-norm exceeds ~50, rsLoRA's amplification is destabilizing the run; abort and skip to Submission C with `use_rslora=False`.

### Compatibility note
Unsloth supports `use_rslora` as a passthrough to PEFT (verified in late-2024 release notes). If the kernel log shows "unknown kwarg: use_rslora", the installed PEFT version is too old — bump packages. **Do not bundle with an LR change** (Submission C) — confounds attribution.

---

## Submission C — Lower LR (2e-4 → 1e-4)

### Change
`src/train.py:21`:

```python
LR              = 1e-4   # was 2e-4
```

### Why
With 9 LoRA module types, α=64, and rsLoRA scaling (after Submission B), update magnitude per step is on the aggressive end. MoE bases are sensitive to over-large updates because the router gate is **frozen** — all gradient flows through routed experts and can desynchronize their specialization. Halving LR is the canonical "next thing to try" when accuracy plateaus despite a healthy loss curve.

### Verification
- Final train loss should be ~10-20% **higher** than Submission B's final loss (less overfit).
- Loss curve should look smoother — fewer spikes.
- If LB regresses by >0.3, revert to LR=2e-4 and proceed to D.

---

## Submission D — Warmup ratio (5 steps → 10%)

### Change
`src/train.py`:

1. Delete line 23: `WARMUP_STEPS = 5` (no longer used).
2. In `SFTConfig`, replace `warmup_steps=WARMUP_STEPS` (line 86) with:

```python
warmup_ratio                  = 0.1,
```

### Why
5 steps over ~96 total ≈ 5% — fine in isolation, but once B+C land (rsLoRA + lower LR change effective gradient magnitudes early in training), the standard 10% warmup is a better fit. Cosine still peaks at the configured LR; the schedule just spends ~10 steps ramping instead of 5.

### Verification
- Trainer log should show LR peaking at step ~10 (not step 5).
- Train loss curve should look almost identical to C in late training; differences will be in the first ~20 steps.

---

## Submission E (REVISED) — Fractional epochs via `max_steps`

### Change
`src/train.py:18`:

```python
NUM_EPOCHS      = 2          # cosine target; max_steps caps actual run
```

In `SFTConfig`, add a `max_steps` cap to fit the 8h watchdog with margin:

```python
max_steps                     = 125,   # ~1.3 epochs at len(dataset)//64 per epoch
```

### Why
The original plan called for 2 full epochs (~192 steps). At 5h per epoch this becomes ~10h — past the 9h Kaggle hard wall and the 8h watchdog. Fractional epochs via `max_steps=125` gives ~30% more training (~6.5h wall-clock) while staying inside the budget. The `num_train_epochs=2` keeps the cosine scheduler computing decay over the longer horizon, even though `max_steps` cuts off before completion — this is the same trick used in many published reasoning-SFT recipes.

### Verification
- Total training time should land at **~6 to 6.5 hours** in the kernel log. If it exceeds 7.5h, lower `max_steps` to 110.
- Final train loss should be **lower** than Submissions B-D (more steps = more fitting).
- LB risk: this is the highest-risk lever (potential overfitting with no held-out signal). If LB regresses, the lever fails and we don't try further epoch increases.

### Fallback if E regresses
Revert `max_steps` and `NUM_EPOCHS`. Consider DoRA (`use_dora=True`) as an alternative capacity boost — but DoRA is ~30% slower per step, so combine it with `max_steps=70` to keep wall-clock equivalent.

---

## Levers reserved for "after E"

If A-E don't reach a satisfying ceiling, the next round of single-change experiments — in priority order:

1. **PiSSA initialization** (`init_lora_weights="pissa"`) — large potential gain but Unsloth integration is finicky; expect ~30 min of debugging on the first try.
2. **DoRA** (`use_dora=True`) — well-documented +0.3-1.0 over rsLoRA; pair with reduced `max_steps` due to per-step cost.
3. **LR ↓ further to 5e-5** — only if Submission C showed clear monotone improvement from 2e-4 → 1e-4.
4. **`adam_beta2=0.99`** — stabilizes second-moment estimates on long runs; cheap, low-prior gain.
5. **Re-test assistant-only loss masking** — user reported null-result, but if it was tried before rsLoRA + lm_head removal, the masking + smaller adapter combination may behave differently. One last shot before declaring it dead.

---

# Workflow improvements (5h iterations are expensive)

These compound on top of any submission. Items marked **(implement before B)** are no-regret upgrades worth applying once.

### 1. **(implement before B)** Persistent training-trace JSONL
Write `(step, loss, grad_norm, lr)` to `/kaggle/working/training_trace.jsonl` from a `TrainerCallback`. After each kernel finishes, download alongside the adapter and diff against prior runs. Lets you compare ablations precisely **without re-running the baseline** for every comparison. Cost: ~30 lines in `src/train.py`. **Cumulative savings: many hours.**

### 2. **(implement before B)** Local smoke test on tiny subset
Add a `--smoke` flag (or env var) that:
- Loads the same code path
- Trains for `max_steps=5` on the first 32 rows
- Asserts loss decreased and adapter saved

Run this locally on whatever GPU you have (or a tiny Kaggle CPU notebook if no local GPU) **before every Kaggle push**. Catches typos, dimension errors, dependency-version breakage. Cost: ~50 lines, runs in 2-5 min. **Saves an entire 5h kernel run per typo.**

### 3. Concurrent Kaggle kernel slots
Kaggle Pro accounts (or free with quota) allow multiple concurrent GPU kernel runs. If you can run 2-3 in parallel, **B + C + D could run in the same 5h window** instead of sequentially over 15h. Caveat: each run still consumes a separate submission slot, and the Kaggle leaderboard rate-limits submissions per day — check your daily limit first. Mechanism: push three differently-named kernels (`nemotron-lora-sft-b`, `-c`, `-d`) by editing `kernel-metadata.json`.

### 4. Pre-baked package dataset
`main.py:91-100` does `pip install -q --no-index --find-links` for ~7 packages every kernel run — costs 3-5 min. Pre-build a Kaggle dataset that contains the *already-installed* `pydeps/` directory (just copy `/kaggle/working/pydeps` from one successful run into a new dataset, e.g., `tranbadat/nemotron-pydeps`). Then `main.py` only needs to `sys.path.insert(0, "/kaggle/input/nemotron-pydeps/pydeps")`. **Saves 3-5 min per run.**

### 5. Verify TRL/Transformers versions and bump if old
The version-print line added in Submission A (`main.py:151`) will reveal the installed versions in the next kernel log. If TRL < 0.13 or Transformers < 4.46, the silent grad-accum loss-averaging bug is active — that's a free ~0.5-1pt regression masquerading as variance. Fix by bumping the versions in `mayukh18/nemotron-packages` (or replacing with your own offline package dataset).

### 6. Dataset preprocessing cache
`build_sft_dataset` + `apply_chat_template` rebuild from CSV every run. Save the tokenized HF Dataset to disk once, load via `Dataset.load_from_disk` thereafter. Cost: 20 lines. Savings: 5-15 min per run depending on dataset size and tokenizer speed.

### 7. Investigate `attn_implementation="eager"`
`src/train.py:48` forces eager attention. Eager is the slowest path. If Nemotron supports `flash_attention_2` or `sdpa` under Unsloth, switching could 2-3x training throughput — taking 5h down to ~2h. **Risk:** MoE routing may interact badly with flash; test in a smoke run first. **If it works, this single change reorders all of the above.**

### 8. Loss-trajectory short-run screening
For each new lever (B-E), train a short screening run (`max_steps=20`, ~1h) before committing the full 5h run. If the short-run loss trajectory diverges in an obviously-bad way (NaN, plateau, explosion), abort. If it tracks the baseline trajectory, proceed to full run. **Trades 1h screening for 5h saved on bad configs.**

### 9. Minimize the install footprint
`main.py:96-97` installs `bitsandbytes`, `accelerate`, `datasets` — all of these are likely already pulled in by `unsloth` as transitive deps. Trimming the explicit list might reduce reinstall time. Low ROI unless #4 isn't done.

### 10. Recover the watchdog margin
`KAGGLE_TIMEOUT_HOURS = 8.0` in `main.py:23`. Saving the adapter takes ~5 min, zipping ~30s. Could safely raise to **8.5** to gain headroom for Submission E. Don't go higher — Kaggle's hard wall is 9h.

---

## Recommended action sequence

1. **Today (no Kaggle push needed):**
   - Implement #1 (training-trace JSONL) and #2 (local smoke test) — both touch only your repo, both pay off on every future run.
   - Inspect the version output from Submission A's log when it lands; act on #5 if needed.

2. **Submission A pushed:**
   - Wait for result, log score in `MEMORY.md`.

3. **Submission B (rsLoRA):**
   - Apply diff from this file.
   - Run smoke test locally first.
   - Push to Kaggle.

4. **Concurrent if possible:** if Kaggle quota allows 2-3 concurrent kernels and the daily submission limit isn't a blocker, prep B/C/D as separate kernel-metadata files and push them in parallel.

5. **Iterate through C → D → E**, one decision per LB result.

---

## Bookkeeping

After each result, update `memory/project_status.md` with:
- Submission letter, score delta, what changed
- Whether to keep the change in the running config or revert
- Any unexpected log signals (grad-norm spikes, OOM warnings, training-trace anomalies)

Keep a running "current best config" in `src/train.py` — it should always reflect the highest-scoring LB submission, with experimental changes layered on top temporarily.
