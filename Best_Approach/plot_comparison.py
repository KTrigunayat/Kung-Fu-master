"""
Script to compare multiple training runs with different hyperparameters.
Automatically detects all training logs and generates comparison plots.
"""

import os
import sys
from utils.plotting import compare_multiple_runs, plot_hyperparameter_grid
import glob

def find_training_logs(base_dir="."):
    """Find all training_log.csv files in subdirectories."""
    csv_files = []
    labels = []
    
    # Look for results_* directories
    for results_dir in glob.glob(f"{base_dir}/results*"):
        csv_path = os.path.join(results_dir, "training_log.csv")
        if os.path.exists(csv_path):
            # Extract configuration name from directory
            config_name = os.path.basename(results_dir).replace("results_", "")
            csv_files.append(csv_path)
            labels.append(config_name)
    
    return csv_files, labels


def main():
    print("="*60)
    print("TRAINING COMPARISON TOOL")
    print("="*60)
    
    # Find all training logs
    csv_files, labels = find_training_logs()
    
    if len(csv_files) == 0:
        print("\nNo training logs found!")
        print("Make sure you have trained models with logs in results_* folders.")
        return
    
    print(f"\nFound {len(csv_files)} training run(s):")
    for label, csv_file in zip(labels, csv_files):
        print(f"  - {label}: {csv_file}")
    
    if len(csv_files) == 1:
        print("\nOnly one training run found. Need at least 2 runs for comparison.")
        print("Train with different hyperparameters to compare results.")
        return
    
    # Generate comparison plots
    print("\nGenerating comparison plots...")
    
    # 1. Main comparison plot
    compare_multiple_runs(
        csv_files, 
        labels, 
        "comparison_all_runs.png",
        title="Hyperparameter Comparison - All Runs"
    )
    
    # 2. Grid comparison
    plot_hyperparameter_grid(".", "comparison_grid.png")
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - comparison_all_runs.png (overlay comparison)")
    print("  - comparison_grid.png (grid view)")
    print("\nOpen these files to see the comparison!")


if __name__ == "__main__":
    main()
