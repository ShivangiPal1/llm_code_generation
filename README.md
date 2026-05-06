# An Empirical Assessment of LLMs for Code Generation Tasks

## Introduction
Large Language Models (LLMs) have shown remarkable capabilities in automating software engineering tasks, specifically code generation. This project presents an empirical assessment comparing multiple LLMs on code generation tasks to understand their effectiveness. The evaluation leverages the standard HumanEval dataset.

## Methodology

### Dataset
The pipeline uses the **HumanEval** dataset, which consists of Python programming problems. Each task includes a prompt (function signature and docstring), a reference solution, and hidden test cases. 

### Models Evaluated
For demonstration purposes, this pipeline employs mock models that simulate generation outputs at different performance tiers. They can be readily swapped with actual API-based models (e.g., GPT-3.5, Llama-3, CodeGen) using the `LLMInterface`.
- **GPT-3.5 (Mock)**
- **Llama-3-8B (Mock)**
- **CodeGen-350M (Mock)**

### Evaluation Metrics
We measure performance using strictly three metrics:
1. **BLEU Score**: Measures n-gram overlap between the generated code and the canonical reference solution, applying smoothing for shorter sequences.
2. **Accuracy**: Computed using strict Exact Match (ignoring leading/trailing whitespace). This ensures safety by not requiring sandboxed execution of arbitrary generated code.
3. **F1 Score**: Treats code correctness as a classification problem (Correct=1, Incorrect=0). Since all dataset instances are valid tasks (True Label=1), F1 is computed based on true positives (exact matches) and false negatives (mismatches).

## Setup & Instructions

### Requirements
- Python 3.8+
- Required libraries are listed in `requirements.txt`.

### Installation
```bash
pip install -r requirements.txt
```

### Running the Pipeline
```bash
python main.py
```

## Results
The pipeline generates the following outputs in the `data/` directory:
- `detailed_results.csv` / `detailed_results.json`: Granular per-task metrics.
- `summary_results.csv`: Aggregated metrics for each model.
- `bleu_comparison.png`, `accuracy_comparison.png`, `f1_comparison.png`: Visual bar charts for straightforward empirical comparison.

## Conclusion
This empirical setup provides a reproducible, structured framework to compare LLMs. By modifying `model_implementations.py`, researchers can extend this pipeline to evaluate any state-of-the-art model consistently.
