# Plotting and Visualization Guide

This guide explains all the plotting and visualization features in the Best Approach implementation.

---

## Automatic Plot Generation

### After Training Completes

When training finishes (or is interrupted with Ctrl+C), the following files are **automatically generated** in your results folder:

#### 1. Reward Plot (`rewards_*.png`)
- Shows average reward over 100 episodes
- Shows maximum reward achieved
- Helps visualize learning progress

#### 2. Loss Plot (`loss_*.png`)
- Shows TD loss over training
- Helps identify training stability issues
- Lower loss generally indicates better learning

#### 3. Epsilon/Learning Rate Plot
- `epsilon_*.png` - If using epsilon-greedy exploration
- `learning_rate_*.png` - If using LR scheduler
- Shows exploration/learning rate decay over time

#### 4. Summary Plot (`summary_*.png`)
- 4-panel overview combining all metrics
- Best for quick assessment of training run
- Includes: rewards, loss, episodes, and epsilon/LR

#### 5. Statistics Report (`statistics_*.txt`)
- Text file with detailed training statistics
- Includes: final scores, best scores, milestones
- Easy to compare across runs

### File Naming Convention

Files are named based on your hyperparameters:
```
rewards_LR0.00025_BS64_G0.99_DDQN_Dueling_Noisy_PER_N3.png
```

This makes it easy to identify which configuration produced which results!

---

## Comparing Multiple Runs

### Method 1: Manual Comparison

1. **Train with first configuration:**
```bash
python train.py
# Results saved to results_best/
```

2. **Modify hyperparameters in config.py:**
```python
LEARNING_RATE = 0.0005  # Changed from 0.00025
```

3. **Train again (results go to different folder):**
```bash
python train.py
# Results saved to results_best/ with different filename
```

4. **Generate comparison plots:**
```bash
python plot_comparison.py
```

This creates:
- `comparison_all_runs.png` - Overlay of all runs
- `comparison_grid.png` - Grid view of all runs

### Method 2: Automated Experiments

Run multiple experiments automatically:

```bash
python run_experiments.py
```

This will:
1. Run 5 pre-configured experiments:
   - Standard DQN (baseline)
   - Double DQN only
   - Full Rainbow DQN
   - High learning rate variant
   - Large batch size variant

2. Each experiment saves to its own folder:
   - `results_baseline_standard_dqn/`
   - `results_double_dqn_only/`
   - `results_full_rainbow/`
   - `results_high_lr/`
   - `results_large_batch/`

3. Automatically generates comparison plots at the end

**Note:** This takes a long time (5x training duration)!

---

## Understanding the Plots

### Reward Plot

```
┌─────────────────────────────────────┐
│  Reward vs Training Steps           │
│                                     │
│  40k ┤                         ╭─── │ ← Final performance
│  30k ┤                    ╭────╯    │
│  20k ┤              ╭─────╯         │
│  10k ┤        ╭─────╯               │
│   0k ┤────────╯                     │
│      └─────────────────────────────│
│      0    0.5M  1M   1.5M  2M  2.5M│
└─────────────────────────────────────┘
```

**What to look for:**
- ✅ Steady upward trend = Good learning
- ✅ Plateaus at high value = Converged
- ⚠️ High variance = Unstable training
- ❌ Flat line = Not learning

### Loss Plot

```
┌─────────────────────────────────────┐
│  Loss vs Training Steps             │
│                                     │
│  1.0 ┤╮                             │
│  0.8 ┤╰╮                            │
│  0.6 ┤ ╰╮                           │
│  0.4 ┤  ╰─╮                         │
│  0.2 ┤    ╰────────────────────    │ ← Stable low loss
│      └─────────────────────────────│
│      0    0.5M  1M   1.5M  2M  2.5M│
└─────────────────────────────────────┘
```

**What to look for:**
- ✅ Decreasing trend = Learning
- ✅ Stabilizes at low value = Good
- ⚠️ Increasing = Overfitting or instability
- ❌ Spikes = Training issues

### Comparison Plot

Shows multiple runs overlaid:

```
┌─────────────────────────────────────┐
│  Multiple Runs Comparison           │
│                                     │
│  40k ┤         ╭─── Rainbow (best)  │
│  30k ┤      ╭──╯                    │
│  20k ┤   ╭──╯  ╭─── Double DQN      │
│  10k ┤╭──╯  ╭──╯                    │
│   0k ┤╯  ╭──╯ ← Standard DQN        │
│      └─────────────────────────────│
│      0    0.5M  1M   1.5M  2M  2.5M│
└─────────────────────────────────────┘
```

**What to look for:**
- Which configuration learns fastest?
- Which achieves highest final score?
- Which is most stable (least variance)?

---

## Customizing Plots

### Modify Plotting Code

Edit `utils/plotting.py` to customize:

```python
# Change figure size
fig, ax = plt.subplots(figsize=(16, 8))  # Wider plot

# Change colors
ax.plot(df['step'], df['avg_reward'], color='red')

# Add more metrics
ax.plot(df['step'], df['custom_metric'], label='Custom')

# Change style
plt.style.use('ggplot')  # Different style
```

### Generate Custom Plots

Create your own plotting script:

```python
from utils.plotting import plot_training_results
import pandas as pd
import matplotlib.pyplot as plt

# Load your data
df = pd.read_csv('results_best/training_log.csv')

# Create custom plot
plt.figure(figsize=(12, 6))
plt.plot(df['step'], df['avg_reward'])
plt.title('My Custom Plot')
plt.savefig('my_custom_plot.png')
```

---

## Plotting Functions Reference

### `plot_training_results(csv_file, save_dir, config_name)`
Generates all standard plots for a single training run.

**Parameters:**
- `csv_file`: Path to training_log.csv
- `save_dir`: Directory to save plots
- `config_name`: Name for this configuration

**Generates:**
- rewards_*.png
- loss_*.png
- epsilon_*.png (if applicable)
- learning_rate_*.png (if applicable)
- summary_*.png

### `compare_multiple_runs(csv_files, labels, save_path, title)`
Creates overlay comparison of multiple runs.

**Parameters:**
- `csv_files`: List of CSV file paths
- `labels`: List of labels for each run
- `save_path`: Where to save comparison plot
- `title`: Plot title

**Generates:**
- Single comparison plot with all runs overlaid

### `plot_hyperparameter_grid(results_dir, save_path)`
Creates grid of subplots for multiple runs.

**Parameters:**
- `results_dir`: Directory containing multiple result folders
- `save_path`: Where to save grid plot

**Generates:**
- Grid plot with one subplot per configuration

### `generate_statistics_report(csv_file, save_path)`
Generates text report with training statistics.

**Parameters:**
- `csv_file`: Path to training_log.csv
- `save_path`: Where to save report

**Generates:**
- Text file with detailed statistics

---

## Example Workflows

### Workflow 1: Single Training Run

```bash
# Train
python train.py

# Check results
ls results_best/
# You'll see: rewards_*.png, loss_*.png, summary_*.png, statistics_*.txt

# View plots
# Open the PNG files in your image viewer
```

### Workflow 2: Compare Two Learning Rates

```bash
# Train with LR = 0.00025 (default)
python train.py

# Edit config.py: LEARNING_RATE = 0.0005
# Edit config.py: LOG_FOLDER = "results_high_lr"

# Train with high LR
python train.py

# Compare
python plot_comparison.py

# View comparison_all_runs.png
```

### Workflow 3: Full Hyperparameter Search

```bash
# Run all experiments
python run_experiments.py

# Wait for all to complete (this takes a long time!)

# Comparison plots are automatically generated

# View:
# - comparison_all_runs.png
# - comparison_grid.png
# - Individual plots in each results_* folder
```

### Workflow 4: Custom Analysis

```python
# custom_analysis.py
import pandas as pd
import matplotlib.pyplot as plt

# Load multiple runs
df1 = pd.read_csv('results_best/training_log.csv')
df2 = pd.read_csv('results_high_lr/training_log.csv')

# Custom comparison
plt.figure(figsize=(12, 6))
plt.plot(df1['episode'], df1['avg_reward'], label='Default LR')
plt.plot(df2['episode'], df2['avg_reward'], label='High LR')
plt.xlabel('Episodes')
plt.ylabel('Average Reward')
plt.legend()
plt.savefig('custom_comparison.png')
```

---

## Troubleshooting

### Plots not generated?

**Check:**
1. Is matplotlib installed? `pip install matplotlib pandas`
2. Did training complete? Plots generate in `finally` block
3. Check for errors in console output

### Comparison script finds no runs?

**Check:**
1. Do you have multiple `results_*` folders?
2. Does each folder have `training_log.csv`?
3. Run from the Best_Approach directory

### Plots look weird?

**Try:**
1. Update matplotlib: `pip install --upgrade matplotlib`
2. Change style in `utils/plotting.py`
3. Increase figure size for better visibility

### Out of memory when plotting?

**Solution:**
1. Plot fewer runs at once
2. Reduce data points (sample every Nth row)
3. Use smaller figure sizes

---

## Tips for Better Visualizations

### 1. Use Descriptive Names
When modifying `LOG_FOLDER`, use descriptive names:
```python
LOG_FOLDER = "results_lr0.001_bs128_per"  # Good
LOG_FOLDER = "results_test1"              # Bad
```

### 2. Keep Training Logs
Don't delete old results folders - they're useful for comparison!

### 3. Document Changes
Keep notes on what hyperparameters you changed:
```bash
# notes.txt
results_best: Default Rainbow DQN
results_high_lr: LR=0.0005 (2x higher)
results_no_per: Disabled PER to test impact
```

### 4. Use TensorBoard Too
Plots are great for final analysis, but TensorBoard is better for real-time monitoring:
```bash
tensorboard --logdir=results_best/tensorboard
```

### 5. Save Important Plots
Copy good plots to a separate folder for presentations/reports:
```bash
mkdir important_results
cp results_best/summary_*.png important_results/
```

---

## Summary

The Best Approach implementation includes comprehensive plotting features:

✅ **Automatic plot generation** after training
✅ **Comparison tools** for multiple runs  
✅ **Statistics reports** for detailed analysis
✅ **Customizable** plotting functions
✅ **Automated experiments** with built-in comparison

This makes it easy to:
- Visualize training progress
- Compare hyperparameters
- Identify best configurations
- Present results professionally

Happy plotting! 📊
