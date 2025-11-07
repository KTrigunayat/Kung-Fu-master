"""
Script to compare different algorithm configurations.
Run multiple training sessions with different settings to see which works best.
"""

import subprocess
import sys

configurations = [
    {
        "name": "Full Rainbow DQN",
        "settings": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": True,
            "USE_PER": True,
        }
    },
    {
        "name": "Standard DQN",
        "settings": {
            "USE_DOUBLE_DQN": False,
            "USE_DUELING_DQN": False,
            "USE_NOISY_NETS": False,
            "USE_PER": False,
        }
    },
    {
        "name": "Double DQN Only",
        "settings": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": False,
            "USE_NOISY_NETS": False,
            "USE_PER": False,
        }
    },
    {
        "name": "Dueling + Double DQN",
        "settings": {
            "USE_DOUBLE_DQN": True,
            "USE_DUELING_DQN": True,
            "USE_NOISY_NETS": False,
            "USE_PER": False,
        }
    },
]

def modify_config(settings):
    """Modify config.py with new settings."""
    with open("config.py", "r") as f:
        lines = f.readlines()
    
    with open("config.py", "w") as f:
        for line in lines:
            modified = False
            for key, value in settings.items():
                if line.startswith(f"{key} ="):
                    f.write(f"{key} = {value}\n")
                    modified = True
                    break
            if not modified:
                f.write(line)

def run_comparison():
    """Run training with different configurations."""
    print("="*60)
    print("Algorithm Comparison Tool")
    print("="*60)
    print("\nThis will train the agent with different configurations.")
    print("Each run will take several hours. Results will be saved separately.\n")
    
    for i, config in enumerate(configurations, 1):
        print(f"\n[{i}/{len(configurations)}] Running: {config['name']}")
        print("-"*60)
        
        # Modify config
        modify_config(config['settings'])
        
        # Update log folder to separate results
        log_folder_setting = f"LOG_FOLDER = \"results_{config['name'].lower().replace(' ', '_')}\""
        with open("config.py", "r") as f:
            content = f.read()
        content = content.replace('LOG_FOLDER = "results_best"', log_folder_setting)
        with open("config.py", "w") as f:
            f.write(content)
        
        print(f"Configuration: {config['settings']}")
        print("Starting training...")
        
        # Run training
        try:
            subprocess.run([sys.executable, "train.py"], check=True)
        except KeyboardInterrupt:
            print(f"\nTraining interrupted for {config['name']}")
            response = input("Continue with next configuration? (y/n): ")
            if response.lower() != 'y':
                break
        except Exception as e:
            print(f"Error during training: {e}")
            continue
    
    print("\n" + "="*60)
    print("Comparison complete!")
    print("Check the results_* folders for each configuration's performance.")
    print("="*60)

if __name__ == "__main__":
    print("WARNING: This will modify config.py and run multiple long training sessions.")
    response = input("Continue? (y/n): ")
    if response.lower() == 'y':
        run_comparison()
    else:
        print("Cancelled.")
