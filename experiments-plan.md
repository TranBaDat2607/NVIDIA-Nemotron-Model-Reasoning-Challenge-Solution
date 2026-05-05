# Experiments Plan

Baseline = 6th submission, commit `f3e2bbe`, **LB 0.84**. All experiments below are single-variable changes against this baseline (ablation discipline — bundling breaks attribution).

## Submissions

| # | Branch              | Change                                                                  | Result            |
|---|---------------------|-------------------------------------------------------------------------|-------------------|
| A | `exp/submission-a`  | Drop `lm_head` from TARGET_MODULES + disable NEFTune (bundled — bad)    | **0.83** ↓ REVERTED |
| B | `exp/submission-b`  | `use_rslora=True` (sdpa override to eager by Unsloth → no-op)           | **0.41** ↓ REVERTED |
| C | `exp/submission-c`  | LR `2e-4` → `1e-4`                                                      | pending           |
| D | TBD                 | Augment Tong + Haiku solve-only rows + strip trailing `\boxed{}`        | pending           |
| E | TBD                 | NEFTune α `5.0` → `10.0`                                                | pending           |

---

## Submission A — Result (2026-05-04, LB 0.83)

Bundled drop-`lm_head` + disable-NEFTune. Cannot attribute the regression to either change individually — that's the lesson. Logs: high initial loss (23.58), plateau at ~3.0 from epoch 0.31 onward, similar to baseline but ending lower-quality.

Decision: REVERTED. Branch preserved as `exp/submission-a`. Future: if we want to test these knobs, do them as **separate** single-variable submissions.

---

## Submission B — Result (2026-05-05, LB 0.41)

Catastrophic regression — 0.84 → 0.41.

### What actually changed

The branch had two commits:
- `f9d3636` — `use_rslora=True`
- `a570bd6` — `attn_implementation="sdpa"` (was `"eager"`)

But the kernel log line 71 says: `Unsloth: Nemotron_H does not support SDPA - switching to fast eager.` So **the sdpa change was silently overridden** — meaning this is a clean rsLoRA-only ablation. The collapse is fully attributable to `use_rslora=True`.

### Log signals

| Signal               | Submission B           | 0.84 baseline (approx)  |
|----------------------|------------------------|-------------------------|
| Step-10 loss         | 16.30                  | ~3-5                    |
| Step-10 grad_norm    | **20.54**              | ~5.6                    |
| Mid-training loss    | recovered to ~2.87     | ~2.9                    |
| Final train_loss     | 4.43                   | similar                 |
| LB                   | **0.41**               | 0.84                    |

The grad_norm gate ("abort if > 50") was set too lax — 20.54 was already 3.7× baseline and should have been the warning.

### Root cause

`α=64, r=32` already gives `α/r = 2.0` (the MoE-alpha=2r rule from `feedback_moe_lora_alpha.md`). rsLoRA replaces that with `α/√r ≈ 11.3` — a **5.65× compounding** on top of an already-amplified scaling. The first 5 warmup steps applied this multiplied scaling to:
- `lm_head` adapter → distorted vocab projection
- `mlp.experts.gate_up_proj` / `down_proj` → scrambled MoE expert routing

`max_grad_norm=1.0` clipping muted but did not prevent the early-warmup damage. Once weights were corrupted, training loss recovered (optimizer found a local minimum that fits teacher-forced next-token prediction), but inference quality (full CoT → `\boxed{}` answer) collapsed. Train-loss-OK + LB-tanks is the canonical signature of this failure mode.

Saved as memory rule: `feedback_rslora_compounding.md`. Future reference: rsLoRA and MoE-alpha=2r are redundant compensations for under-scaling — never compound them. If you want rsLoRA, drop α so `α/√r ≈ 2.0` (for r=32, α ≈ 11).

### Decision

REVERTED. Branch preserved as `exp/submission-b`. `main` stays at `f3e2bbe` (0.84).

---

## Submission C — Plan (LR 2e-4 → 1e-4)

### Rationale

The 0.84 baseline's step-10 grad_norm is ~5.6 with `max_grad_norm=1.0` clipping active — i.e. the unclipped gradient is large enough that clipping is doing real work in early training. A more conservative LR may converge to a slightly better local minimum. Smallest, most attributable knob to turn after a collapse.

### Files to modify

`src/train.py` line 31:
```python
LR = 1e-4    # was 2e-4
```

No other changes. Hold:
- LORA_RANK=32, LORA_ALPHA=64 (α/r=2.0, MoE rule)
- `use_rslora` NOT set (keep at default False)
- `attn_implementation="eager"` (Nemotron_H doesn't support sdpa, no point changing)
- TARGET_MODULES includes `lm_head`
- NEFTune α=5.0
- Cosine scheduler, 5 warmup steps, max_grad_norm=1.0
- Everything else identical to `f3e2bbe`

### Verification gates (read from kernel log)

1. **Trainable params unchanged**: `print_trainable_parameters` should report **888,154,112** (same as Submission B — only LR changed).
2. **Step-10 loss & grad_norm**: should be ≤ baseline (loss < 5, grad_norm < 6). If grad_norm is still > 10, the LR drop didn't help; if loss is much higher (e.g. > 8), LR may now be too low to make early progress.
3. **Final train_loss**: expect similar to baseline (~2.7-2.9) or slightly lower.
4. **Runtime**: ~5-5.3h (no per-step overhead change).

### Decision tree

- **C improves (LB > 0.84)**: keep LR=1e-4 on main; next experiment = data augmentation (Submission D).
- **C regresses or null (LB ≤ 0.84)**: revert; next experiment = data augmentation anyway (independent dimension).
- **C explodes (LB < 0.7)**: investigate before continuing — something else is wrong.

---

## Notes for future submissions

- One variable per submission. No bundling.
- Watch step-10 grad_norm and compare to baseline 5.6 — > 3× is a red flag even if absolute is "fine".
- Train-loss-looks-OK does NOT imply the LB will be OK. Always verify on LB.
- `kaggle_logs.md` is the latest run's full log (gitignored).
