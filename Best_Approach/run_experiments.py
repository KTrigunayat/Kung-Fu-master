"""
Script to run multiple training experiments with different hyperparameters.
Each experiment will generate its own plots for comparison.
"""

import subprocess
import sys
import os
import shutil

# Define experiment configurations
EXPERIMENTS = [
    {
        "name": "baseline_standard_dqn",
        "description": "Standard DQN (no improvements)",
        "config": {
            "USE_DOUBLE_DQN": False,
            "USE_DUELING_DQN": False,
            "USE_NOISY_NETS": False,
            "USE_PER": False,
            "N_STEP": 1,
            "LEARNING_RATE": 0.00025,
            "BATCH_SIZE": 64,
        }
    },
    {
        "name": "double_dqn_only",
        "description": "Double DQN only",
        "config": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": False,
            "USE_NOISY_NETS": False,
            "USE_PER": False,
            "N_STEP": 1,
            "LEARNING_RATE": 0.00025,
            "BATCH_SIZE": 64,
        }
    },
    {
        "name": "full_rainbow",
        "description": "Full Rainbow DQN (all improvements)",
        "config": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
            "N_STEP": 3,
            "LEARNING_RATE": 0.00025,
            "BATCH_SIZE": 64,
        }
    },
    {
        "name": "high_lr",
        "description": "Rainbow with higher learning rate",
        "config": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
            "N_STEP": 3,
            "LEARNING_RATE": 0.0005,  # 2x higher
            "BATCH_SIZE": 64,
        }
    },
    {
        "name": "large_batch",
        "description": "Rainbow with larger batch size",
        "config": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
            "N_STEP": 3,
            "LEARNING_RATE": 0.00025,
            "BATCH_SIZE": 128,  # 2x larger
        }
    },
]


def modify_config(config_changes):
    """Modify config.py with new settings."""
    # Backup original config
    if not os.path.exists("config.py.backup"):
        shutil.copy("config.py", "config.py.backup")
    
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    with open("config.py", "w") as f:
        for line in lines:
            modified = False
            for key, value in config_changes.items():
                if line.strip().startswith(f"{key} ="):
                    if isinstance(value, bool):
                        f.write(f"{key} = {value}\n")
                    elif isinstance(value, str):
                        f.write(f'{key} = "{value}"\n')
                    else:
                        f.write(f"{key} = {value}\n")
                    modified = True
                    break
            if not modified:
                f.write(line)


def restore_config():
    """Restore original config."""
    if os.path.exists("config.py.backup"):
        shutil.copy("config.py.backup", "config.py")
        os.remove("config.py.backup")


def run_experiment(experiment):
    """Run a single experiment."""
    print("\n" + "="*70)
    print(f"EXPERIMENT: {experiment['name']}")
    print(f"Description: {experiment['description']}")
    print("="*70)
    print("\nConfiguration:")
    for key, value in experiment['config'].items():
        print(f"  {key}: {value}")
    print()
    
    # Modify config
    config_with_log = experiment['config'].copy()
    config_with_log['LOG_FOLDER'] = f"results_{experiment['name']}"
    modify_config(config_with_log)
    
    # Run training
    try:
        print("Starting training...")
        subprocess.run([sys.executable, "train.py"], check=True)
        print(f"\n✓ Experiment '{experiment['name']}' completed successfully!")
    except KeyboardInterrupt:
        print(f"\n⚠ Experiment '{experiment['name']}' interrupted by user.")
        return False
    except Exception as e:
        print(f"\n✗ Experiment '{experiment['name']}' failed: {e}")
        return False
    
    return True


def main():
    print("="*70)
    print("HYPERPARAMETER EXPERIMENT RUNNER")
    print("="*70)
    print(f"\nThis will run {len(EXPERIMENTS)} experiments with different configurations.")
    print("Each experiment will train for the full duration specified in config.py.")
    print("\nExperiments to run:")
    for i, exp in enumerate(EXPERIMENTS, 1):
        print(f"  {i}. {exp['name']}: {exp['description']}")
    
    print("\n" + "="*70)
    response = input("\nProceed with all experiments? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    # Run experiments
    completed = []
    failed = []
    
    for i, experiment in enumerate(EXPERIMENTS, 1):
        print(f"\n\n{'='*70}")
        print(f"RUNNING EXPERIMENT {i}/{len(EXPERIMENTS)}")
        print(f"{'='*70}")
        
        success = run_experiment(experiment)
        
        if success:
            completed.append(experiment['name'])
        else:
            failed.append(experiment['name'])
            response = input("\nContinue with remaining experiments? (y/n): ")
            if response.lower() != 'y':
                break
    
    # Restore original config
    restore_config()
    
    # Summary
    print("\n\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    print(f"\nCompleted: {len(completed)}/{len(EXPERIMENTS)}")
    if completed:
        print("\nSuccessful experiments:")
        for name in completed:
            print(f"  ✓ {name}")
    if failed:
        print("\nFailed experiments:")
        for name in failed:
            print(f"  ✗ {name}")
    
    if len(completed) >= 2:
        print("\n" + "="*70)
        print("GENERATING COMPARISON PLOTS")
        print("="*70)
        try:
            subprocess.run([sys.executable, "plot_comparison.py"], check=True)
        except Exception as e:
            print(f"Failed to generate comparison plots: {e}")
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
