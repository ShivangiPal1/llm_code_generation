import os
from datasets import load_dataset
from typing import List, Dict, Any

def load_humaneval_dataset() -> List[Dict[str, Any]]:
    """
    Loads the HumanEval dataset from HuggingFace.
    Returns a list of dictionaries containing:
    - task_id
    - prompt (function signature and docstring)
    - canonical_solution (reference code)
    - test (test cases)
    - entry_point (name of the function)
    """
    print("Loading HumanEval dataset...")
    # Load dataset from HuggingFace
    dataset = load_dataset("openai_humaneval")
    
    tasks = []
    for item in dataset["test"]:
        tasks.append({
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "reference": item["canonical_solution"],
            "test": item["test"],
            "entry_point": item["entry_point"]
        })
        
    print(f"Loaded {len(tasks)} tasks.")
    return tasks
