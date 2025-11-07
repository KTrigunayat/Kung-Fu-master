import os
import torch

# --- Environment Settings ---
ENV_ID = "ALE/KungFuMaster-v5"
N_ENVS = 8                # Parallel environments
RENDER_MODE_AGENT = "rgb_array"
RENDER_MODE_HUMAN = "human"

# --- RAM State (no image processing needed) ---
STATE_SIZE = 128          # Atari RAM size
USE_RAM = True            # Use RAM instead of screen pixels

# --- SARSA Hyperparameters ---
GAMMA = 0.9
LEARNING_RATE = 0.001
LAMBDA = 0.9              # Eligibility trace decay (for SARSA(λ))

# --- Epsilon-Greedy Exploration ---
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 500000  # Decay over 500k steps

# --- Training Settings ---
TRAINING_STARTS = 1000    # Start learning after this many steps
TOTAL_TIMESTEPS = 2500000 # 2.5 million timesteps
UPDATE_FREQUENCY = 1      # Update every step (online learning)

# --- Network Architecture ---
HIDDEN_UNITS = [256, 128]

# --- LOG ---
LOG_FOLDER = "results_linear_lr0.001_g0.9"
LOG_FILE = f"{LOG_FOLDER}/training_log.csv"
LOG_EVERY_N_STEPS = 1000
LOG_BEST_MODEL_AS = "best_kungfu_sarsa_"
LOG_FINAL_MODEL_AS = "kungfu_sarsa_final"
CHECKPOINT_FOLDER = f"{LOG_FOLDER}/checkpoints"

# --- Hardware Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create necessary directories
os.makedirs(LOG_FOLDER, exist_ok=True)
os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Algorithm: SARSA with Linear Function Approximation")
print(f"State representation: RAM ({STATE_SIZE} bytes)")
print(f"Network: {HIDDEN_UNITS} hidden units")
