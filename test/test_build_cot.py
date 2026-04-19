import sys
import os
import pandas as pd

# Add the project root to sys.path so we can import src.data_utils
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.data_utils import detect_task, build_cot

def main():
    csv_path = os.path.join(project_root, "data_local", "train.csv")
    
    print(f"Loading dataset from: {csv_path}\n")
    try:
        # Load enough rows to find 3 examples of each task
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        return

    # Keep track of how many examples we've collected for each task
    task_counts = {
        "bit_manipulation": 0,
        "encryption": 0,
        "unit_conversion": 0,
        "gravity": 0,
        "roman": 0,
        "equation": 0
    }
    
    examples_found = 0
    total_needed = 3 * len(task_counts)

    for idx, row in df.iterrows():
        prompt = str(row['prompt'])
        answer = str(row['answer'])
        
        # 1. Detect the task
        task = detect_task(prompt)
        
        # If it's a known task and we haven't found 3 examples yet
        if task in task_counts and task_counts[task] < 3:
            task_counts[task] += 1
            examples_found += 1
            
            # 2. Build the CoT
            cot = build_cot(prompt, answer, task)
            
            print(f"================ Example {task_counts[task]}/3 for Task: {task.upper()} (Row idx: {idx}, ID: {row['id']}) ================")
            print(f"Prompt:\n{prompt}\n")
            print(f"Answer: {answer}")
            print("-" * 30 + " Generated CoT " + "-" * 30)
            print(cot.strip())
            print("=" * 90 + "\n")
            
        # Stop early if we have found 3 examples for each task
        if examples_found >= total_needed:
            break

if __name__ == "__main__":
    main()
