"""
Comprehensive Experiment Runner
Runs 4 hyperparameter combinations for each of the 3 approaches:
- Linear SARSA (4 configs)
- Base DQN (4 configs)
- Best Rainbow DQN (4 configs)

Total: 12 experiments
Generates grid plots for each approach showing epsilon and reward curves.
"""

import subprocess
import sys
import os
import shutil
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================================

LINEAR_EXPERIMENTS = [
    {
        "name": "linear_lr0.001_g0.9",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.9,
            "HIDDEN_UNITS": "[256, 128]",
        }
    },
    {
        "name": "linear_lr0.001_g0.99",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.99,
            "HIDDEN_UNITS": "[256, 128]",
        }
    },
    {
        "name": "linear_lr0.0001_g0.9",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.0001,
            "GAMMA": 0.9,
            "HIDDEN_UNITS": "[256, 128]",
        }
    },
    {
        "name": "linear_lr0.0001_g0.99",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.0001,
            "GAMMA": 0.99,
            "HIDDEN_UNITS": "[256, 128]",
        }
    },
]

BASE_DQN_EXPERIMENTS = [
    {
        "name": "base_lr0.01_g0.9",
        "folder": ".",
        "config": {
            "LEARNING_RATE": 0.01,
            "GAMMA": 0.9,
            "BATCH_SIZE": 32,
        }
    },
    {
        "name": "base_lr0.01_g0.99",
        "folder": ".",
        "config": {
            "LEARNING_RATE": 0.01,
            "GAMMA": 0.99,
            "BATCH_SIZE": 32,
        }
    },
    {
        "name": "base_lr0.001_g0.9",
        "folder": ".",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.9,
            "BATCH_SIZE": 32,
        }
    },
    {
        "name": "base_lr0.001_g0.99",
        "folder": ".",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.99,
            "BATCH_SIZE": 32,
        }
    },
]

RAINBOW_EXPERIMENTS = [
    {
        "name": "rainbow_lr0.01_g0.9",
        "folder": "Best_Approach",
        "config": {
            "LEARNING_RATE": 0.01,
            "GAMMA": 0.9,
            "BATCH_SIZE": 64,
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
        }
    },
    {
        "name": "rainbow_lr0.01_g0.99",
        "folder": "Best_Approach",
        "config": {
            "LEARNING_RATE": 0.01,
            "GAMMA": 0.99,
            "BATCH_SIZE": 64,
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
        }
    },
    {
        "name": "rainbow_lr0.001_g0.9",
        "folder": "Best_Approach",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.9,
            "BATCH_SIZE": 64,
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
        }
    },
    {
        "name": "rainbow_lr0.001_g0.99",
        "folder": "Best_Approach",
        "config": {
            "LEARNING_RATE": 0.001,
            "GAMMA": 0.99,
            "BATCH_SIZE": 64,
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
        }
    },
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def modify_config(folder, config_changes):
    """Modify config.py with new settings."""
    config_path = os.path.join(folder, "config.py")
    backup_path = os.path.join(folder, "config.py.backup")
    
    # Backup original config
    if not os.path.exists(backup_path):
        shutil.copy(config_path, backup_path)
    
    with open(config_path, "r") as f:
        lines = f.readlines()
    
    with open(config_path, "w") as f:
        for line in lines:
            modified = False
            for key, value in config_changes.items():
                if line.strip().startswith(f"{key} ="):
                    if isinstance(value, bool):
                        f.write(f"{key} = {value}\n")
                    elif isinstance(value, str) and not value.startswith("["):
                        f.write(f'{key} = "{value}"\n')
                    else:
                        f.write(f"{key} = {value}\n")
                    modified = True
                    break
            if not modified:
                f.write(line)


def restore_config(folder):
    """Restore original config."""
    config_path = os.path.join(folder, "config.py")
    backup_path = os.path.join(folder, "config.py.backup")
    
    if os.path.exists(backup_path):
        shutil.copy(backup_path, config_path)
        os.remove(backup_path)


def run_experiment(experiment):
    """Run a single experiment."""
    print("\n" + "="*80)
    print(f"EXPERIMENT: {experiment['name']}")
    print("="*80)
    print(f"Folder: {experiment['folder']}")
    print("Configuration:")
    for key, value in experiment['config'].items():
        print(f"  {key}: {value}")
    print()
    
    # Modify config
    config_with_log = experiment['config'].copy()
    config_with_log['LOG_FOLDER'] = f"results_{experiment['name']}"
    modify_config(experiment['folder'], config_with_log)
    
    # Run training
    try:
        print("Starting training...")
        start_time = time.time()
        subprocess.run(
            [sys.executable, "train.py"],
            cwd=experiment['folder'],
            check=True
        )
        elapsed = time.time() - start_time
        print(f"\n✓ Completed in {elapsed/60:.1f} minutes")
        return True
    except KeyboardInterrupt:
        print(f"\n⚠ Interrupted by user")
        return False
    except Exception as e:
        print(f"\n✗ Failed: {e}")
        return False
    finally:
        restore_config(experiment['folder'])


def plot_grid_comparison(experiments, approach_name, save_path):
    """
    Create a 2x4 grid plot showing epsilon and reward curves.
    Top row: Epsilon decay
    Bottom row: Reward curves
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    for idx, exp in enumerate(experiments):
        csv_path = os.path.join(exp['folder'], f"results_{exp['name']}", "training_log.csv")
        
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found")
            continue
        
        df = pd.read_csv(csv_path)
        
        # Extract LR and gamma from config
        lr = exp['config'].get('LEARNING_RATE', 0)
        gamma = exp['config'].get('GAMMA', 0)
        
        # Top row: Epsilon
        ax_eps = axes[0, idx]
        if 'epsilon' in df.columns:
            ax_eps.plot(df['step'], df['epsilon'], linewidth=2, color='red')
            ax_eps.set_ylabel('Epsilon', fontsize=10, color='red')
            ax_eps.tick_params(axis='y', labelcolor='red')
        ax_eps.set_title(f'LR = {lr}, γ = {gamma}', fontsize=11, fontweight='bold')
        ax_eps.grid(True, alpha=0.3)
        ax_eps.set_xlabel('Steps', fontsize=9)
        
        # Bottom row: Reward
        ax_reward = axes[1, idx]
        ax_reward.plot(df['step'], df['avg_reward'], linewidth=2, color='blue')
        ax_reward.set_ylabel('Reward', fontsize=10, color='blue')
        ax_reward.tick_params(axis='y', labelcolor='blue')
        ax_reward.set_xlabel('Steps', fontsize=9)
        ax_reward.grid(True, alpha=0.3)
    
    plt.suptitle(f'{approach_name} - Hyperparameter Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Grid plot saved to {save_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*80)
    print("COMPREHENSIVE EXPERIMENT RUNNER")
    print("="*80)
    print("\nThis will run 12 experiments:")
    print("  - 4 Linear SARSA configurations")
    print("  - 4 Base DQN configurations")
    print("  - 4 Rainbow DQN configurations")
    print("\nEach experiment trains for 2.5M timesteps.")
    print("Estimated total time: 12-24 hours (depending on hardware)")
    print("\n" + "="*80)
    
    response = input("\nProceed with all experiments? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    all_experiments = [
        ("Linear SARSA", LINEAR_EXPERIMENTS),
        ("Base DQN", BASE_DQN_EXPERIMENTS),
        ("Rainbow DQN", RAINBOW_EXPERIMENTS),
    ]
    
    results = {
        "Linear SARSA": [],
        "Base DQN": [],
        "Rainbow DQN": [],
    }
    
    total_experiments = sum(len(exps) for _, exps in all_experiments)
    current = 0
    
    # Run all experiments
    for approach_name, experiments in all_experiments:
        print("\n\n" + "="*80)
        print(f"STARTING {approach_name.upper()} EXPERIMENTS")
        print("="*80)
        
        for exp in experiments:
            current += 1
            print(f"\n[{current}/{total_experiments}] Running {exp['name']}...")
            
            success = run_experiment(exp)
            results[approach_name].append({
                "name": exp['name'],
                "success": success
            })
            
            if not success:
                response = input("\nContinue with remaining experiments? (y/n): ")
                if response.lower() != 'y':
                    break
    
    # Generate grid plots for each approach
    print("\n\n" + "="*80)
    print("GENERATING COMPARISON PLOTS")
    print("="*80)
    
    plot_grid_comparison(LINEAR_EXPERIMENTS, "Linear SARSA", "linear_sarsa_comparison.png")
    plot_grid_comparison(BASE_DQN_EXPERIMENTS, "Base DQN", "base_dqn_comparison.png")
    plot_grid_comparison(RAINBOW_EXPERIMENTS, "Rainbow DQN", "rainbow_dqn_comparison.png")
    
    # Summary
    print("\n\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    
    for approach_name, approach_results in results.items():
        successful = sum(1 for r in approach_results if r['success'])
        total = len(approach_results)
        print(f"\n{approach_name}: {successful}/{total} successful")
        for r in approach_results:
            status = "✓" if r['success'] else "✗"
            print(f"  {status} {r['name']}")
    
    print("\n" + "="*80)
    print("GENERATED PLOTS:")
    print("  - linear_sarsa_comparison.png")
    print("  - base_dqn_comparison.png")
    print("  - rainbow_dqn_comparison.png")
    print("="*80)
    print("\nAll experiments complete!")


if __name__ == "__main__":
    main()
