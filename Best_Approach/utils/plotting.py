import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path

def plot_training_results(csv_file, save_dir, config_name="training"):
    """
    Generate comprehensive training plots from CSV log file.
    
    Args:
        csv_file: Path to training_log.csv
        save_dir: Directory to save plots
        config_name: Name for this configuration
    """
    if not os.path.exists(csv_file):
        print(f"Warning: CSV file not found: {csv_file}")
        return
    
    # Read CSV
    df = pd.read_csv(csv_file)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    
    # 1. Reward Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['step'], df['avg_reward'], label='Average Reward (100 episodes)', linewidth=2, color='blue')
    ax.plot(df['step'], df['max_reward'], label='Max Reward', linewidth=1, alpha=0.5, color='green')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title(f'Training Rewards - {config_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rewards_{config_name}.png", dpi=150)
    plt.close()
    
    # 2. Loss Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['step'], df['loss'], label='TD Loss', linewidth=2, color='red')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'Training Loss - {config_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/loss_{config_name}.png", dpi=150)
    plt.close()
    
    # 3. Epsilon Plot (if exists)
    if 'epsilon' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df['step'], df['epsilon'], label='Epsilon', linewidth=2, color='purple')
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Epsilon', fontsize=12)
        ax.set_title(f'Exploration Rate - {config_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/epsilon_{config_name}.png", dpi=150)
        plt.close()
    
    # 4. Learning Rate Plot (if exists)
    if 'lr' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df['step'], df['lr'], label='Learning Rate', linewidth=2, color='orange')
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Learning Rate', fontsize=12)
        ax.set_title(f'Learning Rate Schedule - {config_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        plt.tight_layout()
        plt.savefig(f"{save_dir}/learning_rate_{config_name}.png", dpi=150)
        plt.close()
    
    # 5. Combined Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Rewards
    axes[0, 0].plot(df['step'], df['avg_reward'], linewidth=2, color='blue')
    axes[0, 0].set_xlabel('Steps')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Average Reward (100 episodes)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(df['step'], df['loss'], linewidth=2, color='red')
    axes[0, 1].set_xlabel('Steps')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('TD Loss')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Episodes vs Reward
    axes[1, 0].plot(df['episode'], df['avg_reward'], linewidth=2, color='green')
    axes[1, 0].set_xlabel('Episodes')
    axes[1, 0].set_ylabel('Average Reward')
    axes[1, 0].set_title('Reward vs Episodes')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Epsilon or LR
    if 'epsilon' in df.columns:
        axes[1, 1].plot(df['step'], df['epsilon'], linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].set_title('Exploration Rate')
    elif 'lr' in df.columns:
        axes[1, 1].plot(df['step'], df['lr'], linewidth=2, color='orange')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Training Summary - {config_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/summary_{config_name}.png", dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {save_dir}/")


def compare_multiple_runs(csv_files, labels, save_path, title="Training Comparison"):
    """
    Compare multiple training runs on the same plot.
    
    Args:
        csv_files: List of CSV file paths
        labels: List of labels for each run
        save_path: Path to save comparison plot
        title: Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))
    
    for csv_file, label, color in zip(csv_files, labels, colors):
        if not os.path.exists(csv_file):
            print(f"Warning: {csv_file} not found, skipping...")
            continue
            
        df = pd.read_csv(csv_file)
        
        # Average Reward
        axes[0, 0].plot(df['step'], df['avg_reward'], label=label, linewidth=2, color=color)
        
        # Max Reward
        axes[0, 1].plot(df['step'], df['max_reward'], label=label, linewidth=2, color=color)
        
        # Loss
        axes[1, 0].plot(df['step'], df['loss'], label=label, linewidth=2, color=color, alpha=0.7)
        
        # Episodes
        axes[1, 1].plot(df['episode'], df['avg_reward'], label=label, linewidth=2, color=color)
    
    # Configure subplots
    axes[0, 0].set_xlabel('Training Steps', fontsize=11)
    axes[0, 0].set_ylabel('Average Reward', fontsize=11)
    axes[0, 0].set_title('Average Reward (100 episodes)', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Training Steps', fontsize=11)
    axes[0, 1].set_ylabel('Max Reward', fontsize=11)
    axes[0, 1].set_title('Maximum Reward', fontsize=12, fontweight='bold')
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Training Steps', fontsize=11)
    axes[1, 0].set_ylabel('Loss', fontsize=11)
    axes[1, 0].set_title('TD Loss', fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Episodes', fontsize=11)
    axes[1, 1].set_ylabel('Average Reward', fontsize=11)
    axes[1, 1].set_title('Reward vs Episodes', fontsize=12, fontweight='bold')
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"✓ Comparison plot saved to {save_path}")


def plot_hyperparameter_grid(results_dir, save_path):
    """
    Create a grid of plots comparing different hyperparameter configurations.
    
    Args:
        results_dir: Directory containing multiple result folders
        save_path: Path to save the grid plot
    """
    # Find all CSV files in subdirectories
    csv_files = []
    labels = []
    
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            if file == 'training_log.csv':
                csv_path = os.path.join(root, file)
                # Extract configuration name from path
                config_name = os.path.basename(root)
                csv_files.append(csv_path)
                labels.append(config_name)
    
    if not csv_files:
        print(f"No training logs found in {results_dir}")
        return
    
    # Create grid plot
    n_configs = len(csv_files)
    n_cols = min(3, n_configs)
    n_rows = (n_configs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_configs == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, (csv_file, label) in enumerate(zip(csv_files, labels)):
        df = pd.read_csv(csv_file)
        
        ax = axes[idx]
        ax.plot(df['step'], df['avg_reward'], linewidth=2, color='blue', label='Avg Reward')
        ax.plot(df['step'], df['max_reward'], linewidth=1, alpha=0.5, color='green', label='Max Reward')
        ax.set_xlabel('Steps', fontsize=10)
        ax.set_ylabel('Reward', fontsize=10)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_configs, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Hyperparameter Comparison Grid', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"✓ Hyperparameter grid saved to {save_path}")


def generate_statistics_report(csv_file, save_path):
    """
    Generate a text report with training statistics.
    
    Args:
        csv_file: Path to training_log.csv
        save_path: Path to save the report
    """
    if not os.path.exists(csv_file):
        print(f"Warning: CSV file not found: {csv_file}")
        return
    
    df = pd.read_csv(csv_file)
    
    report = []
    report.append("=" * 60)
    report.append("TRAINING STATISTICS REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Basic info
    report.append(f"Total Steps: {df['step'].max():,}")
    report.append(f"Total Episodes: {df['episode'].max():,}")
    report.append("")
    
    # Reward statistics
    report.append("REWARD STATISTICS:")
    report.append(f"  Final Average Reward: {df['avg_reward'].iloc[-1]:.2f}")
    report.append(f"  Best Average Reward: {df['avg_reward'].max():.2f}")
    report.append(f"  Max Single Episode Reward: {df['max_reward'].max():.2f}")
    report.append(f"  Mean Average Reward: {df['avg_reward'].mean():.2f}")
    report.append(f"  Std Average Reward: {df['avg_reward'].std():.2f}")
    report.append("")
    
    # Loss statistics
    report.append("LOSS STATISTICS:")
    report.append(f"  Final Loss: {df['loss'].iloc[-1]:.6f}")
    report.append(f"  Mean Loss: {df['loss'].mean():.6f}")
    report.append(f"  Min Loss: {df['loss'].min():.6f}")
    report.append(f"  Max Loss: {df['loss'].max():.6f}")
    report.append("")
    
    # Learning progress
    first_1000 = df[df['step'] <= 1000000]['avg_reward'].mean() if len(df[df['step'] <= 1000000]) > 0 else 0
    last_1000 = df[df['step'] >= df['step'].max() - 1000000]['avg_reward'].mean()
    improvement = ((last_1000 - first_1000) / max(abs(first_1000), 1)) * 100
    
    report.append("LEARNING PROGRESS:")
    report.append(f"  First 1M steps avg reward: {first_1000:.2f}")
    report.append(f"  Last 1M steps avg reward: {last_1000:.2f}")
    report.append(f"  Improvement: {improvement:.1f}%")
    report.append("")
    
    # Milestones
    report.append("MILESTONES:")
    for threshold in [5000, 10000, 15000, 20000, 25000, 30000]:
        milestone_df = df[df['avg_reward'] >= threshold]
        if len(milestone_df) > 0:
            step = milestone_df['step'].iloc[0]
            episode = milestone_df['episode'].iloc[0]
            report.append(f"  Reached {threshold:,} reward at step {step:,} (episode {episode:,})")
    
    report.append("")
    report.append("=" * 60)
    
    # Save report
    with open(save_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"✓ Statistics report saved to {save_path}")
    
    # Also print to console
    print('\n'.join(report))
