import os
import argparse
import random
from utils.data_loader import load_humaneval_dataset
from models.model_implementations import OpenRouterModel
from evaluation.evaluator import Evaluator
from utils.visualization import generate_visualizations

def main():
    parser = argparse.ArgumentParser(description="Empirical Assessment of LLMs for Code Generation")
    parser.add_argument("--api-key", type=str, required=True, help="OpenRouter API Key")
    parser.add_argument(
        "--models",
        type=str,
        default="openai/gpt-3.5-turbo,anthropic/claude-3-haiku,google/gemini-pro",
        help="Comma-separated list of models"
    ) 
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of tasks to evaluate for testing")
    parser.add_argument("--output-dir", type=str, default="data", help="Directory to save the outputs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()

    print("--- Empirical Assessment of LLMs for Code Generation ---")
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    
    # 1. Load Dataset
    tasks = load_humaneval_dataset()
    if args.limit is not None:
        tasks = tasks[:args.limit]
        print(f"Limiting evaluation to {args.limit} tasks.")
    
    # 2. Initialize Models
    model_names = [m.strip() for m in args.models.split(",")]
    models = [OpenRouterModel(model_name=name, api_key=args.api_key) for name in model_names]
    
    # 3. Run Evaluation Pipeline
    evaluator = Evaluator(models=models, tasks=tasks, output_dir=args.output_dir)
    summary_df = evaluator.run_evaluation()
    
    # 4. Generate Visualizations
    summary_csv_path = os.path.join(args.output_dir, "results.csv")
    charts_dir = os.path.join(args.output_dir, "charts")
    generate_visualizations(summary_csv_path=summary_csv_path, output_dir=charts_dir)
    
    print("--- Pipeline Completed Successfully ---")

if __name__ == "__main__":
    main()
