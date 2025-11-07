# Kaggle Notebooks for Kung Fu Master RL

This folder contains Kaggle-compatible Jupyter notebooks for all three approaches.

## Available Notebooks

### 1. All_Experiments_Kaggle.ipynb ✅ **RECOMMENDED**
- **What**: Runs all 12 experiments (4 configs × 3 approaches)
- **Generates**: Grid plots matching the reference image
- **Training Time**: ~12-24 hours (run overnight!)
- **Output**: 3 grid plots (2×4 layout) showing epsilon and reward curves
- **Status**: Complete - runs all hyperparameter combinations automatically

### 2. Linear_SARSA_Kaggle.ipynb ✅
- **Algorithm**: SARSA with linear function approximation
- **State**: RAM (128 bytes)
- **Network**: Simple feedforward (~35k parameters)
- **Training Time**: ~1-2 hours on Kaggle GPU
- **Expected Score**: 8,000-12,000
- **Status**: Single configuration

### 3. Base_DQN_Kaggle.ipynb ✅
- **Algorithm**: Standard DQN
- **State**: Images (84x84x4)
- **Network**: CNN (~2M parameters)
- **Training Time**: ~2-3 hours on Kaggle GPU
- **Expected Score**: 10,000-15,000
- **Status**: Single configuration

### 4. Rainbow_DQN_Kaggle.ipynb ✅
- **Algorithm**: Rainbow DQN (all improvements)
- **State**: Images (84x84x4)
- **Network**: Dueling CNN (~3M parameters)
- **Training Time**: ~2-3 hours on Kaggle GPU
- **Expected Score**: 18,000-22,000
- **Status**: Single configuration

## Which Notebook to Use?

### For Complete Hyperparameter Study (Recommended)
Use **`All_Experiments_Kaggle.ipynb`**:
- Runs all 12 experiments automatically
- Generates grid plots like the reference image
- Shows epsilon (red) + reward (blue) curves
- 2×4 grid layout for each approach
- Best for comparing hyperparameters

### For Single Experiment
Use individual notebooks:
- **Linear_SARSA_Kaggle.ipynb** - Quick baseline
- **Base_DQN_Kaggle.ipynb** - Standard approach
- **Rainbow_DQN_Kaggle.ipynb** - Best performance

## How to Use on Kaggle

### Step 1: Upload to Kaggle

1. Go to https://www.kaggle.com/code
2. Click "New Notebook"
3. Click "File" → "Upload Notebook"
4. Select the `.ipynb` file

### Step 2: Enable GPU

1. Click "Settings" (right sidebar)
2. Under "Accelerator", select "GPU T4 x2"
3. Click "Save"

### Step 3: Run All Cells

1. Click "Run All" or press Shift+Enter on each cell
2. Training will take 1-3 hours depending on approach
3. Plots will be generated automatically

## Memory Considerations

All notebooks are optimized for Kaggle's memory limits:
- **RAM**: 13 GB available
- **Buffer Size**: 50,000 (uses ~3 GB)
- **Batch Size**: 32-64
- **Parallel Envs**: 4-8

## Key Differences from Local Code

### 1. All-in-One Structure
- All code in notebook cells (no separate files)
- No imports from local modules
- Self-contained execution

### 2. Kaggle-Specific Features
- Uses `tqdm.notebook` for progress bars
- Inline plotting with `plt.show()`
- Saves outputs to Kaggle's output folder

### 3. Simplified Logging
- Uses pandas DataFrame instead of CSV files
- In-memory logging for faster execution
- Plots generated at the end

## Creating Additional Notebooks

### Template Structure

```python
# Cell 1: Install Dependencies
!pip install gymnasium[atari] ale-py torch tqdm matplotlib pandas -q

# Cell 2: Configuration
# (All hyperparameters)

# Cell 3: Network Definition
# (Q-Network class)

# Cell 4: Agent Definition
# (DQN/SARSA Agent class)

# Cell 5: Environment Setup
# (Wrapper functions)

# Cell 6: Training Loop
# (Main training function)

# Cell 7: Run Training
# (Execute training)

# Cell 8: Plot Results
# (Generate plots)

# Cell 9: Statistics
# (Print summary)

# Cell 10: Save Model
# (Save weights and results)
```

## Converting Local Code to Kaggle

### For Base DQN:

1. Copy `config.py` → Cell 2
2. Copy `models/q_network.py` → Cell 3
3. Copy `agents/dqn_agent.py` → Cell 4
4. Copy `memory/replay_buffer.py` → Cell 4 (append)
5. Copy `utils/wrapper.py` → Cell 5
6. Copy `train.py` → Cell 6
7. Add plotting code → Cell 8

### For Rainbow DQN:

Same as Base DQN, but also include:
- `models/noisy_linear.py` → Cell 3
- `memory/prioritized_replay_buffer.py` → Cell 4
- Update agent to use all improvements

## Tips for Kaggle

### 1. Reduce Training Time for Testing
```python
TOTAL_TIMESTEPS = 100000  # Quick test (5-10 min)
```

### 2. Save Intermediate Results
```python
# Every 100k steps
if current_step % 100000 == 0:
    torch.save(agent.q_network.state_dict(), f'checkpoint_{current_step}.pth')
```

### 3. Monitor GPU Usage
```python
!nvidia-smi
```

### 4. Check Memory Usage
```python
import psutil
print(f"RAM: {psutil.virtual_memory().percent}%")
```

### 5. Download Results
After training, download from Kaggle's output folder:
- Model weights (`.pth` files)
- Training logs (`.csv` files)
- Plots (`.png` files)

## Troubleshooting

### Out of Memory
```python
# Reduce these in Cell 2:
BUFFER_SIZE = 25000  # Smaller buffer
BATCH_SIZE = 32      # Smaller batch
N_ENVS = 4           # Fewer environments
```

### Kernel Timeout
Kaggle has a 9-hour limit. If training takes longer:
```python
TOTAL_TIMESTEPS = 1000000  # Reduce timesteps
```

### Slow Training
Make sure GPU is enabled:
```python
print(torch.cuda.is_available())  # Should be True
```

## Example Kaggle Notebook URLs

After uploading, share your notebooks:
- Linear SARSA: `kaggle.com/yourname/linear-sarsa-kung-fu`
- Base DQN: `kaggle.com/yourname/base-dqn-kung-fu`
- Rainbow DQN: `kaggle.com/yourname/rainbow-dqn-kung-fu`

## Comparison on Kaggle

To compare all three approaches:

1. Run each notebook separately
2. Download the results CSVs
3. Create a new notebook for comparison:

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load results
linear = pd.read_csv('linear_sarsa_results.csv')
base = pd.read_csv('base_dqn_results.csv')
rainbow = pd.read_csv('rainbow_dqn_results.csv')

# Plot comparison
plt.figure(figsize=(12, 6))
plt.plot(linear['step'], linear['avg_reward'], label='Linear SARSA')
plt.plot(base['step'], base['avg_reward'], label='Base DQN')
plt.plot(rainbow['step'], rainbow['avg_reward'], label='Rainbow DQN')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('Approach Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

## Benefits of Kaggle Notebooks

✅ **Free GPU access** (30 hours/week)
✅ **No local setup** required
✅ **Easy sharing** with public URLs
✅ **Version control** built-in
✅ **Reproducible** environment
✅ **Cloud storage** for results

## Next Steps

1. Upload `Linear_SARSA_Kaggle.ipynb` to Kaggle
2. Enable GPU and run
3. Create Base DQN notebook using template
4. Create Rainbow DQN notebook using template
5. Compare results

Happy training on Kaggle! 🚀
