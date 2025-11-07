import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_training_results(csv_file, save_dir, config_name="training"):
    """Generate training plots from CSV log file."""
    if not os.path.exists(csv_file):
        print(f"Warning: CSV file not found: {csv_file}")
        return
    
    df = pd.read_csv(csv_file)
    os.makedirs(save_dir, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    
    # 1. Reward Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['step'], df['avg_reward'], label='Average Reward (100 episodes)', linewidth=2, color='blue')
    ax.plot(df['step'], df['max_reward'], label='Max Reward', linewidth=1, alpha=0.5, color='green')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title(f'SARSA Training Rewards - {config_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rewards_{config_name}.png", dpi=150)
    plt.close()
    
    # 2. Loss Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['step'], df['loss'], label='TD Error', linewidth=2, color='red')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'SARSA TD Error - {config_name}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/loss_{config_name}.png", dpi=150)
    plt.close()
    
    # 3. Epsilon Plot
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
    
    # 4. Combined Summary
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    axes[0, 0].plot(df['step'], df['avg_reward'], linewidth=2, color='blue')
    axes[0, 0].set_xlabel('Steps')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Average Reward (100 episodes)')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(df['step'], df['loss'], linewidth=2, color='red')
    axes[0, 1].set_xlabel('Steps')
    axes[0, 1].set_ylabel('TD Error')
    axes[0, 1].set_title('TD Error')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(df['episode'], df['avg_reward'], linewidth=2, color='green')
    axes[1, 0].set_xlabel('Episodes')
    axes[1, 0].set_ylabel('Average Reward')
    axes[1, 0].set_title('Reward vs Episodes')
    axes[1, 0].grid(True, alpha=0.3)
    
    if 'epsilon' in df.columns:
        axes[1, 1].plot(df['step'], df['epsilon'], linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Steps')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].set_title('Exploration Rate')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'SARSA Training Summary - {config_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/summary_{config_name}.png", dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {save_dir}/")


def generate_statistics_report(csv_file, save_path):
    """Generate text report with training statistics."""
    if not os.path.exists(csv_file):
        print(f"Warning: CSV file not found: {csv_file}")
        return
    
    df = pd.read_csv(csv_file)
    
    report = []
    report.append("=" * 60)
    report.append("SARSA TRAINING STATISTICS REPORT")
    report.append("=" * 60)
    report.append("")
    
    report.append(f"Total Steps: {df['step'].max():,}")
    report.append(f"Total Episodes: {df['episode'].max():,}")
    report.append("")
    
    report.append("REWARD STATISTICS:")
    report.append(f"  Final Average Reward: {df['avg_reward'].iloc[-1]:.2f}")
    report.append(f"  Best Average Reward: {df['avg_reward'].max():.2f}")
    report.append(f"  Max Single Episode Reward: {df['max_reward'].max():.2f}")
    report.append(f"  Mean Average Reward: {df['avg_reward'].mean():.2f}")
    report.append(f"  Std Average Reward: {df['avg_reward'].std():.2f}")
    report.append("")
    
    report.append("TD ERROR STATISTICS:")
    report.append(f"  Final TD Error: {df['loss'].iloc[-1]:.6f}")
    report.append(f"  Mean TD Error: {df['loss'].mean():.6f}")
    report.append(f"  Min TD Error: {df['loss'].min():.6f}")
    report.append(f"  Max TD Error: {df['loss'].max():.6f}")
    report.append("")
    
    first_1000 = df[df['step'] <= 500000]['avg_reward'].mean() if len(df[df['step'] <= 500000]) > 0 else 0
    last_1000 = df[df['step'] >= df['step'].max() - 500000]['avg_reward'].mean()
    improvement = ((last_1000 - first_1000) / max(abs(first_1000), 1)) * 100
    
    report.append("LEARNING PROGRESS:")
    report.append(f"  First 500k steps avg reward: {first_1000:.2f}")
    report.append(f"  Last 500k steps avg reward: {last_1000:.2f}")
    report.append(f"  Improvement: {improvement:.1f}%")
    report.append("")
    
    report.append("MILESTONES:")
    for threshold in [2000, 5000, 8000, 10000, 12000, 15000]:
        milestone_df = df[df['avg_reward'] >= threshold]
        if len(milestone_df) > 0:
            step = milestone_df['step'].iloc[0]
            episode = milestone_df['episode'].iloc[0]
            report.append(f"  Reached {threshold:,} reward at step {step:,} (episode {episode:,})")
    
    report.append("")
    report.append("=" * 60)
    
    with open(save_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"✓ Statistics report saved to {save_path}")
    print('\n'.join(report))
