"""
Post-training inference using the fine-tuned LoRA adapter.
Generates predictions for test.csv and packages the submission.
"""

import os
import torch
import pandas as pd
from src.data_utils import extract_boxed, load_test_data, package_submission


def run_inference(adapter_path: str, test_csv: str, output_dir: str, model_path: str) -> str:
    """
    Load base model + LoRA adapter, run inference on test_csv,
    save predictions to submission.csv, and package submission.zip.
    Returns the path to submission.csv.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print("[inference] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[inference] Loading base model + LoRA adapter...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    print("[inference] Loading test data...")
    test_df = load_test_data(test_csv)
    print(f"[inference] {len(test_df)} test examples.")

    predictions = []
    for idx, row in test_df.iterrows():
        inputs = tokenizer(
            row["formatted_prompt"],
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to("cuda")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        answer = extract_boxed(decoded)

        print(f"[inference] id={row['id']} | decoded={decoded[:80]!r} | answer={answer!r}")
        predictions.append({"id": row["id"], "answer": answer})

    submission_csv = os.path.join(output_dir, "submission.csv")
    pd.DataFrame(predictions).to_csv(submission_csv, index=False)
    print(f"[inference] Predictions saved to {submission_csv}")

    package_submission(adapter_path, output_dir)
    return submission_csv
