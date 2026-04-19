import sys
import os
import pandas as pd

# Add the project root to sys.path so we can import src.data_utils
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.data_utils import detect_task

def main():
    csv_path = os.path.join(project_root, "data_local", "train.csv")
    
    print(f"Loading first 10 rows from: {csv_path}\n")
    try:
        df = pd.read_csv(csv_path, nrows=10)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        return

    for idx, row in df.iterrows():
        prompt = str(row['prompt'])
        answer = str(row['answer'])
        
        # Call detect_task from src/data_utils.py
        task = detect_task(prompt)
        
        print(f"--- Example {idx + 1} (ID: {row['id']}) ---")
        print(f"Prompt Sneak Peek: {prompt[:80]}...")
        print(f"Detected Task: {task}")
        print("-" * 50)

if __name__ == "__main__":
    main()
