"""
Create grid plots matching the reference image style.
Shows epsilon decay (red) and reward curves (blue) in a 2x4 grid.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import glob

def create_grid_plot(csv_files, labels, title, save_path):
    """
    Create a 2x4 grid plot with epsilon and reward curves.
    
    Args:
        csv_files: List of 4 CSV file paths
        labels: List of 4 labels (LR, gamma combinations)
        title: Plot title
        save_path: Where to save the plot
    """
    fig = plt.figure(figsize=(20, 10))
    
    # Create grid: 2 rows, 4 columns
    for idx, (csv_file, label) in enumerate(zip(csv_files, labels)):
        if not os.path.exists(csv_file):
            print(f"Warning: {csv_file} not found, skipping...")
            continue
        
        df = pd.read_csv(csv_file)
        
        # Top row: Epsilon (red) and Reward (blue) on same plot
        ax1 = plt.subplot(2, 4, idx + 1)
        
        # Plot epsilon (red, left y-axis)
        if 'epsilon' in df.columns:
            color = 'red'
            ax1.set_xlabel('Steps', fontsize=10)
            ax1.set_ylabel('Epsilon', color=color, fontsize=10)
            ax1.plot(df['step'], df['epsilon'], color=color, linewidth=2)
            ax1.tick_params(axis='y', labelcolor=color)
            ax1.set_ylim([0, 1.1])
        
        # Plot reward (blue, right y-axis)
        ax2 = ax1.twinx()
        color = 'blue'
        ax2.set_ylabel('Reward', color=color, fontsize=10)
        ax2.plot(df['step'], df['avg_reward'], color=color, linewidth=2)
        ax2.tick_params(axis='y', labelcolor=color)
        
        ax1.set_title(label, fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Bottom row: Reward vs Episodes
        ax3 = plt.subplot(2, 4, idx + 5)
        ax3.plot(df['episode'], df['avg_reward'], color='blue', linewidth=2)
        ax3.set_xlabel('Episodes', fontsize=10)
        ax3.set_ylabel('Reward', fontsize=10)
        ax3.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Grid plot saved to {save_path}")


def find_experiment_results(pattern):
    """Find all result folders matching a pattern."""
    folders = glob.glob(f"**/results_{pattern}*", recursive=True)
    results = []
    
    for folder in folders:
        csv_path = os.path.join(folder, "training_log.csv")
        if os.path.exists(csv_path):
            results.append(csv_path)
    
    return sorted(results)


def main():
    """Generate grid plots for all three approaches."""
    
    # Linear SARSA
    print("Generating Linear SARSA comparison...")
    linear_files = find_experiment_results("linear_")
    if len(linear_files) >= 4:
        labels = [
            "LR = 0.001, γ = 0.9",
            "LR = 0.001, γ = 0.99",
            "LR = 0.0001, γ = 0.9",
            "LR = 0.0001, γ = 0.99"
        ]
        create_grid_plot(
            linear_files[:4],
            labels,
            "Linear SARSA - Hyperparameter Comparison",
            "linear_sarsa_grid.png"
        )
    else:
        print(f"Warning: Found only {len(linear_files)} Linear SARSA results, need 4")
    
    # Base DQN
    print("Generating Base DQN comparison...")
    base_files = find_experiment_results("base_")
    if len(base_files) >= 4:
        labels = [
            "LR = 0.01, γ = 0.9",
            "LR = 0.01, γ = 0.99",
            "LR = 0.001, γ = 0.9",
            "LR = 0.001, γ = 0.99"
        ]
        create_grid_plot(
            base_files[:4],
            labels,
            "Base DQN - Hyperparameter Comparison",
            "base_dqn_grid.png"
        )
    else:
        print(f"Warning: Found only {len(base_files)} Base DQN results, need 4")
    
    # Rainbow DQN
    print("Generating Rainbow DQN comparison...")
    rainbow_files = find_experiment_results("rainbow_")
    if len(rainbow_files) >= 4:
        labels = [
            "LR = 0.01, γ = 0.9",
            "LR = 0.01, γ = 0.99",
            "LR = 0.001, γ = 0.9",
            "LR = 0.001, γ = 0.99"
        ]
        create_grid_plot(
            rainbow_files[:4],
            labels,
            "Rainbow DQN - Hyperparameter Comparison",
            "rainbow_dqn_grid.png"
        )
    else:
        print(f"Warning: Found only {len(rainbow_files)} Rainbow DQN results, need 4")
    
    print("\n" + "="*60)
    print("Grid plots generated:")
    print("  - linear_sarsa_grid.png")
    print("  - base_dqn_grid.png")
    print("  - rainbow_dqn_grid.png")
    print("="*60)


if __name__ == "__main__":
    main()
