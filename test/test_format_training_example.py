import sys
import os
import pandas as pd

# Add the project root to sys.path so we can import src.data_utils
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.data_utils import detect_task, format_training_example

TASKS = ["bit_manipulation", "encryption", "unit_conversion", "gravity", "roman", "equation"]

def main():
    csv_path = os.path.join(project_root, "data_local", "train.csv")

    print(f"Loading dataset from: {csv_path}\n")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        return

    # Collect 1 formatted example per task
    seen = {task: False for task in TASKS}

    for idx, row in df.iterrows():
        prompt = str(row['prompt'])
        answer = str(row['answer'])
        task = detect_task(prompt)

        if task in seen and not seen[task]:
            seen[task] = True

            formatted = format_training_example(prompt, answer)

            print(f"{'=' * 90}")
            print(f"TASK: {task.upper()}  |  Row idx: {idx}  |  ID: {row['id']}")
            print(f"{'=' * 90}")

            # Split and label each chat turn for readability
            parts = formatted.split("<|im_end|>")
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if part.startswith("<|im_start|>system"):
                    label = "[SYSTEM]"
                    content = part.replace("<|im_start|>system\n", "", 1)
                elif part.startswith("<|im_start|>user"):
                    label = "[USER]"
                    content = part.replace("<|im_start|>user\n", "", 1)
                elif part.startswith("<|im_start|>assistant"):
                    label = "[ASSISTANT]"
                    content = part.replace("<|im_start|>assistant\n", "", 1)
                else:
                    label = "[OTHER]"
                    content = part

                print(f"\n{label}")
                print("-" * 40)
                print(content)

            # Checks
            has_boxed = f"\\boxed{{{answer}}}" in formatted
            has_system = "<|im_start|>system" in formatted
            has_user = "<|im_start|>user" in formatted
            has_assistant = "<|im_start|>assistant" in formatted

            print(f"\n{'─' * 40} Checks {'─' * 40}")
            print(f"  \\boxed{{{answer}}} present : {'PASS' if has_boxed else 'FAIL'}")
            print(f"  system turn present        : {'PASS' if has_system else 'FAIL'}")
            print(f"  user turn present          : {'PASS' if has_user else 'FAIL'}")
            print(f"  assistant turn present     : {'PASS' if has_assistant else 'FAIL'}")
            print()

        if all(seen.values()):
            break

    missing = [t for t, found in seen.items() if not found]
    if missing:
        print(f"WARNING: No examples found for tasks: {missing}")
    else:
        print("All 6 tasks verified successfully.")

if __name__ == "__main__":
    main()
