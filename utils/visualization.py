import os
import pandas as pd
import matplotlib.pyplot as plt

def generate_visualizations(summary_csv_path: str = "data/results.csv", output_dir: str = "data/charts"):
    """
    Reads the summary CSV and generates bar charts for BLEU, Accuracy, and F1 Score.
    Saves as both PNG and PDF.
    """
    print(f"Generating visualizations from {summary_csv_path}...")
    
    if not os.path.exists(summary_csv_path):
        print(f"Error: {summary_csv_path} not found.")
        return

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(summary_csv_path)
    
    # We will generate a bar chart for each metric
    metrics = ["BLEU", "Accuracy", "F1 Score"]
    colors = ['skyblue', 'lightgreen', 'salmon']
    
    for metric, color in zip(metrics, colors):
        if metric not in df.columns:
            print(f"Warning: Metric {metric} not found in summary results. Skipping chart.")
            continue
            
        plt.figure(figsize=(8, 6))
        plt.bar(df["Model"], df[metric], color=color, edgecolor='black')
        
        plt.title(f'Model Comparison: {metric}', fontsize=14)
        plt.xlabel('Models', fontsize=12)
        plt.ylabel(metric, fontsize=12)
        plt.ylim(0, 1.0) # Assuming max score is 1.0 for these metrics
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on top of bars
        for i, val in enumerate(df[metric]):
            plt.text(i, val + 0.02, f'{val:.2f}', ha='center', fontsize=10)
            
        # Save figure as PNG and PDF
        filename_base = metric.lower().replace(" ", "_") + "_comparison"
        png_path = os.path.join(output_dir, filename_base + ".png")
        pdf_path = os.path.join(output_dir, filename_base + ".pdf")
        
        plt.savefig(png_path, bbox_inches='tight')
        plt.savefig(pdf_path, bbox_inches='tight')
        plt.close()
        print(f"Saved {png_path} and {pdf_path}")
