# NVIDIA Nemotron Model Reasoning Challenge

## Overview
This competition focuses on improving reasoning accuracy using NVIDIA Nemotron models.

Participants develop and evaluate techniques such as prompting strategies, data pipelines, and lightweight fine-tuning on a shared reasoning benchmark created by NVIDIA Research.

The goal is to advance structured reasoning performance in a reproducible and comparable environment.

---

## Objectives
- Improve reasoning accuracy on structured tasks  
- Experiment with different model improvement techniques  
- Contribute reproducible and well-documented solutions  
- Enable fair comparison through a shared benchmark and baseline  

---

## Baseline
- Model: **Nemotron-3-Nano-30B**
- Participants must produce a **LoRA adapter** compatible with this base model

---

## Allowed Approaches
Participants are free to explore and combine:

- Prompt engineering strategies  
- Data filtering and curation  
- Synthetic data generation  
- Reinforcement learning methods  
- Lightweight fine-tuning (e.g., LoRA)  
- Custom pipelines and workflows  

You may use any framework or tooling, including:
- Hugging Face  
- Unsloth  
- Axolotl  
- TRL  
- Other custom solutions  

---

## Submission Requirements
- Submit a `submission.zip` file containing:
  - A LoRA adapter (rank ≤ 32)  
  - `adapter_config.json`  

- The adapter must be compatible with:
  - Nemotron-3-Nano-30B  
  - vLLM inference engine  

---

## Evaluation

### Inference Setup
- Engine: vLLM  
- Temperature: 0.0  
- Top-p: 1.0  
- Max tokens: 7680  
- Max model length: 8192  
- Max LoRA rank: 32  

### Prediction Format
- Model must output the final answer inside:
\boxed{...}


### Scoring
- Extract answer from:
1. `\boxed{}` content (priority)  
2. Fallback heuristics (e.g., last numeric value)  

- A prediction is correct if:
- Exact string match, or  
- Within acceptable numerical tolerance  

- Final metric:
Accuracy = (# correct answers) / (total questions)

---

## Dataset Description

### Task Type
Logical reasoning puzzles requiring identification of transformation rules.

### Domains
- Bit manipulation  
- Algebraic reasoning  
- Pattern transformation  
- Text-based encoding  

---

## Data Files

### `train.csv`
- `id`: Unique puzzle identifier  
- `prompt`: Problem description with examples  
- `answer`: Ground truth solution  

### `test.csv`
- `id`: Unique puzzle identifier  
- `prompt`: Problem description  

---

## Key Constraints
- LoRA rank must be ≤ 32  
- Output must follow `\boxed{}` format  
- Model must run under vLLM constraints  

---

## Recommended Workflow

1. Analyze training data patterns  
2. Design prompting strategies  
3. Improve data quality or generate synthetic samples  
4. Fine-tune using LoRA  
5. Evaluate on benchmark  
6. Iterate and optimize  

---

## Documentation Requirement
To be eligible for prizes:
- Publish a public Kaggle notebook  
- Provide a detailed write-up including:
- Methods  
- Data processing  
- Training setup  
- Evaluation results  

---

## Summary
This challenge provides:
- A shared reasoning benchmark  
- An open model baseline  
- Flexible experimentation space  

The main goal is to advance reasoning capabilities in LLMs through reproducible and well-documented approaches.