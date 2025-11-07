import os
import torch

# --- Environment Settings ---
ENV_ID = "ALE/KungFuMaster-v5"
FRAME_WIDTH = 84
FRAME_HEIGHT = 84
N_ENVS = 11
RENDER_MODE_AGENT = "rgb_array"

# --- Frame stack and skip ---
FRAME_STACK_K = 4    # Fixed: Now consistent with NUM_FRAMES
FRAME_SKIP = 4       # Standard Atari frame skip

# --- base game ui | for human ---
RENDER_MODE_HUMAN = "human"
STEP_DELAY = 0.05
DEFAULT_ACTION = 3

# --- CNN Hyperparameters ---
NUM_FRAMES = 4
CONV_OUT_CHANNELS = [32, 64, 64]
CONV_KERNELS = [8, 4, 3]
CONV_STRIDES = [4, 2, 1]
FC_UNITS = 1024  # Increased from 512
CONV_OUT_SIZE = CONV_OUT_CHANNELS[2] * \
                (((((FRAME_HEIGHT - CONV_KERNELS[0]) // CONV_STRIDES[0] + 1) - CONV_KERNELS[1]) // CONV_STRIDES[1] + 1
                  - CONV_KERNELS[2]) // CONV_STRIDES[2] + 1) ** 2

# --- DQN Hyperparameters ---
BUFFER_SIZE = 500000
BATCH_SIZE = 64
GAMMA = 0.9
LEARNING_RATE = 0.01
TARGET_UPDATE_FREQ = 1        # Soft update every step (tau-based)
TAU = 0.001                   # Soft update parameter
TRAINING_STARTS = 10000       # More initial exploration
TOTAL_TIMESTEPS = 2500000     # 2.5 million timesteps
GRAD_CLIP_NORM = 10.0         # Gradient clipping

# --- N-Step Returns ---
N_STEP = 3                    # Use 3-step returns

# --- Prioritized Experience Replay ---
USE_PER = True
PER_ALPHA = 0.6              # Priority exponent
PER_BETA_START = 0.4         # Importance sampling weight
PER_BETA_FRAMES = 1000000    # Frames to anneal beta to 1.0
PER_EPSILON = 1e-6           # Small constant to prevent zero priority

# --- Epsilon-Greedy Schedule (for comparison mode) ---
USE_NOISY_NETS = True
EPSILON_START = 1.0
EPSILON_END = 0.01           # Lower final epsilon
EPSILON_DECAY_STEPS = 1000000  # Faster decay

# --- Algorithm Selection ---
USE_DOUBLE_DQN = True
USE_DUELING_DQN = True

# --- Mixed Precision Training ---
USE_AMP = True               # Automatic Mixed Precision

# --- LOG ---
LOG_FOLDER = "results_rainbow_lr0.01_g0.9"
LOG_FILE = f"{LOG_FOLDER}/training_log.csv"
LOG_EVERY_N_STEPS = 1000
LOG_CURRENT_BEST_MODEL_AS = "best_kungfu_rainbow_"
LOG_FINAL_BEST_MODEL_AS = "kungfu_rainbow_final"
CHECKPOINT_FOLDER = f"{LOG_FOLDER}/checkpoints"

# --- Learning Rate Schedule ---
USE_LR_SCHEDULER = True
LR_SCHEDULER_PATIENCE = 10
LR_SCHEDULER_FACTOR = 0.5

# --- Hardware Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create necessary directories
os.makedirs(LOG_FOLDER, exist_ok=True)
os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Algorithm: {'Double' if USE_DOUBLE_DQN else 'Standard'} DQN")
print(f"Architecture: {'Dueling' if USE_DUELING_DQN else 'Standard'} Network")
print(f"Exploration: {'Noisy Networks' if USE_NOISY_NETS else 'Epsilon-Greedy'}")
print(f"Memory: {'Prioritized' if USE_PER else 'Uniform'} Experience Replay")
print(f"Returns: {N_STEP}-step")
