"""
Unsloth SFT fine-tuning of Nemotron-3-Nano-30B with full CoT training.

Improvements over the 0.81 baseline:
  - CoT cleaning: truncate boilerplate instead of fragile regex
  - Deduplication: 7830 -> ~6171 unique problems
  - Cosine scheduler with warmup for stable early training
  - Gradient clipping, weight decay, NEFTune for regularization
  - LoRA alpha=64 (scaling factor 2x) for stronger adaptation
  - Lightweight checkpoints (adapter-only, no optimizer states)
"""

import os
import time
import torch
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from src.data_utils import build_sft_dataset, apply_chat_template

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEED            = 123
LORA_RANK       = 32
LORA_ALPHA      = 64       # was 32; scaling factor alpha/rank = 2.0
LORA_DROPOUT    = 0.0
MAX_SEQ_LEN     = 8192
NUM_EPOCHS      = 1
BATCH_SIZE      = 1
GRAD_ACCUM      = 64
LR              = 1e-4    # was 2e-4; conservative LR after Submission B collapse
LR_SCHEDULER    = "cosine" # was "linear"; gentler decay, maintains LR longer
WARMUP_STEPS    = 5        # was 0; ~5% of steps, stabilises early training
MAX_GRAD_NORM   = 1.0      # was 1e9 (off); logs showed grad norms up to 5.7
ADAM_BETA2      = 0.95

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj", "out_proj", "up_proj", "down_proj",
    "lm_head",
]


def run_training(model_path: str, train_csv: str, output_dir: str) -> str:
    """Fine-tune with Unsloth LoRA SFT. Returns the path to the saved adapter."""
    adapter_dir = os.path.join(output_dir, "lora_adapter")
    os.makedirs(adapter_dir, exist_ok=True)

    # --- Load model via Unsloth ---
    print("[train] Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name            = model_path,
        max_seq_length        = MAX_SEQ_LEN,
        load_in_4bit          = False,
        load_in_8bit          = False,
        full_finetuning       = False,
        trust_remote_code     = True,
        unsloth_force_compile = False,
        attn_implementation   = "eager",
        dtype                 = torch.bfloat16,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("[train] Model loaded.")

    # --- LoRA via Unsloth ---
    print(f"[train] Applying LoRA (rank={LORA_RANK})...")
    model = FastLanguageModel.get_peft_model(
        model,
        r                          = LORA_RANK,
        lora_alpha                 = LORA_ALPHA,
        lora_dropout               = LORA_DROPOUT,
        target_modules             = TARGET_MODULES,
        bias                       = "none",
        use_gradient_checkpointing = "unsloth",
        random_state               = SEED,
    )
    model.print_trainable_parameters()

    # Crash fix: Accelerate device map
    if getattr(model, "hf_device_map", None) is None or model.hf_device_map == {}:
        model.hf_device_map = {"": "cuda:0"}

    # --- Prepare dataset ---
    print("[train] Preparing dataset...")
    dataset = build_sft_dataset(train_csv, seed=SEED)
    dataset = apply_chat_template(dataset, tokenizer)

    # --- Training ---
    training_args = SFTConfig(
        output_dir                    = os.path.join(output_dir, "sft_output"),
        num_train_epochs              = NUM_EPOCHS,
        per_device_train_batch_size   = BATCH_SIZE,
        gradient_accumulation_steps   = GRAD_ACCUM,
        learning_rate                 = LR,
        lr_scheduler_type             = LR_SCHEDULER,
        warmup_steps                  = WARMUP_STEPS,
        max_length                    = MAX_SEQ_LEN,
        adam_beta1                    = 0.9,
        adam_beta2                    = ADAM_BETA2,
        adam_epsilon                  = 1e-8,
        weight_decay                  = 0.01,  # was 0.0; mild regularization
        max_grad_norm                 = MAX_GRAD_NORM,
        logging_steps                 = 10,
        save_strategy                 = "steps",
        save_steps                    = 48,           # one mid-training checkpoint
        save_total_limit              = 1,            # keep only 1 checkpoint on disk
        save_only_model               = True,         # adapter only (~1.7GB), no optimizer (~3.6GB)
        bf16                          = True,
        gradient_checkpointing        = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},
        dataloader_num_workers        = 0,
        dataset_num_proc              = 1,
        remove_unused_columns         = False,
        seed                          = SEED,
        report_to                     = "none",
        packing                       = False,
        dataset_text_field            = "text",
        neftune_noise_alpha           = 5.0,  # NEFTune: embedding noise regularizer
    )

    trainer = SFTTrainer(
        model            = model,
        args             = training_args,
        train_dataset    = dataset,
        processing_class = tokenizer,
    )

    steps = len(dataset) // GRAD_ACCUM
    est_hours = steps * 35 / 3600
    print(f"\n[train] Steps: {steps}  (~{est_hours:.1f} hrs estimated)")
    if est_hours > 7:
        print(f"[train] WARNING: estimated {est_hours:.1f}h exceeds 7h safety threshold!")
        print(f"[train] Dataset may be too large. Consider reducing rows or grad_accum.")
    print("[train] Starting training...")
    t0 = time.time()
    trainer.train()
    print(f"[train] Done in {(time.time()-t0)/60:.1f} min")

    # --- Save adapter ---
    print(f"[train] Saving adapter to {adapter_dir}...")
    model.save_pretrained(adapter_dir)
    print(f"[train] Files: {os.listdir(adapter_dir)}")

    if torch.cuda.is_available():
        used = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[train] Peak VRAM: {used:.1f} GB / {total:.1f} GB")

    # Free memory before packaging step
    import gc
    del model, tokenizer, trainer, dataset
    gc.collect()
    torch.cuda.empty_cache()

    return adapter_dir
