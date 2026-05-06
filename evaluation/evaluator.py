import os
import json
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any
from models.llm_interface import LLMInterface
from .metrics import compute_bleu, compute_metrics
from .execution import execute_code_safely

class Evaluator:
    def __init__(self, models: List[LLMInterface], tasks: List[Dict[str, Any]], output_dir: str = "data"):
        self.models = models
        self.tasks = tasks
        self.results_dir = output_dir
        os.makedirs(self.results_dir, exist_ok=True)

    def run_evaluation(self):
        """
        Runs the evaluation pipeline for all models on all tasks.
        """
        all_results = []
        summary_results = []

        print(f"Starting evaluation on {len(self.tasks)} tasks...")

        for model in self.models:
            print(f"Evaluating model: {model.model_name}")
            
            model_results = []
            y_true = []
            y_pred = []
            total_bleu = 0.0

            for task in tqdm(self.tasks, desc=f"{model.model_name} Progress"):
                prompt = task["prompt"]
                reference = task["reference"]
                test_code = task["test"]
                entry_point = task["entry_point"]
                
                # Generate Code
                generated_code = model.generate_code(prompt)
                
                # Compute BLEU
                bleu = compute_bleu(reference, generated_code)
                total_bleu += bleu
                
                # Compute correctness (Execution-based)
                is_correct = execute_code_safely(prompt, generated_code, test_code, entry_point)
                
                # For our dataset, true label is always 1 (there is a valid solution)
                y_true.append(1)
                y_pred.append(1 if is_correct else 0)
                
                model_results.append({
                    "model": model.model_name,
                    "task_id": task["task_id"],
                    "generated_code": generated_code,
                    "bleu_score": bleu,
                    "is_correct": 1 if is_correct else 0
                })

            # Calculate aggregated metrics
            avg_bleu = total_bleu / len(self.tasks) if len(self.tasks) > 0 else 0
            clf_metrics = compute_metrics(y_true, y_pred)
            
            summary_results.append({
                "Model": model.model_name,
                "BLEU": avg_bleu,
                "Accuracy": clf_metrics["accuracy"],
                "F1 Score": clf_metrics["f1_score"]
            })
            
            all_results.extend(model_results)

        # Save detailed results
        df_detailed = pd.DataFrame(all_results)
        df_detailed.to_csv(os.path.join(self.results_dir, "detailed_results.csv"), index=False)
        
        # Save summary results
        df_summary = pd.DataFrame(summary_results)
        df_summary.to_csv(os.path.join(self.results_dir, "results.csv"), index=False)
        with open(os.path.join(self.results_dir, "results.json"), "w") as f:
            json.dump(summary_results, f, indent=4)
        
        print(f"\nEvaluation Complete! Results saved to '{self.results_dir}/' directory.")
        print("\nSummary:")
        print(df_summary.to_string(index=False))
        
        return df_summary
