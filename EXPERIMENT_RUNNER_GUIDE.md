# Comprehensive Experiment Runner Guide

This guide explains how to run all 12 experiments (4 configs × 3 approaches) and generate comparison plots.

---

## Quick Start

```bash
# Run all 12 experiments
python run_all_experiments.py

# Or generate plots from existing results
python plot_grid_results.py
```

---

## What Gets Run

### 12 Total Experiments

#### 1. Linear SARSA (4 configs)
- `linear_lr0.001_g0.9` - LR=0.001, γ=0.9
- `linear_lr0.001_g0.99` - LR=0.001, γ=0.99
- `linear_lr0.0001_g0.9` - LR=0.0001, γ=0.9
- `linear_lr0.0001_g0.99` - LR=0.0001, γ=0.99

#### 2. Base DQN (4 configs)
- `base_lr0.01_g0.9` - LR=0.01, γ=0.9
- `base_lr0.01_g0.99` - LR=0.01, γ=0.99
- `base_lr0.001_g0.9` - LR=0.001, γ=0.9
- `base_lr0.001_g0.99` - LR=0.001, γ=0.99

#### 3. Rainbow DQN (4 configs)
- `rainbow_lr0.01_g0.9` - LR=0.01, γ=0.9
- `rainbow_lr0.01_g0.99` - LR=0.01, γ=0.99
- `rainbow_lr0.001_g0.9` - LR=0.001, γ=0.9
- `rainbow_lr0.001_g0.99` - LR=0.001, γ=0.99

---

## Generated Plots

### Grid Plots (2×4 layout)

Each approach gets a grid plot showing:
- **Top row**: Epsilon decay (red) and Reward (blue) vs Steps
- **Bottom row**: Reward vs Episodes

**Files generated:**
- `linear_sarsa_grid.png`
- `base_dqn_grid.png`
- `rainbow_dqn_grid.png`

### Plot Style

```
┌─────────────────────────────────────────────────────────────┐
│         Approach - Hyperparameter Comparison                │
├───────────┬───────────┬───────────┬───────────┐
│ LR=0.01   │ LR=0.01   │ LR=0.001  │ LR=0.001  │
│ γ=0.9     │ γ=0.99    │ γ=0.9     │ γ=0.99    │
│           │           │           │           │
│ ε (red)   │ ε (red)   │ ε (red)   │ ε (red)   │
│ R (blue)  │ R (blue)  │ R (blue)  │ R (blue)  │
├───────────┼───────────┼───────────┼───────────┤
│ Reward    │ Reward    │ Reward    │ Reward    │
│ vs        │ vs        │ vs        │ vs        │
│ Episodes  │ Episodes  │ Episodes  │ Episodes  │
└───────────┴───────────┴───────────┴───────────┘
```

---

## Time Estimates

### Per Experiment (2.5M timesteps)
- **Linear SARSA**: ~1-2 hours
- **Base DQN**: ~2-3 hours
- **Rainbow DQN**: ~2-3 hours

### Total Time
- **Sequential**: 24-36 hours
- **With interruptions**: Can resume individual experiments

---

## Memory Requirements

All configurations optimized for **8 GB RAM**:
- `BUFFER_SIZE = 50000` (instead of 500000)
- Memory usage: ~3 GB per experiment
- Safe to run on 8 GB systems

---

## Usage

### Run All Experiments

```bash
python run_all_experiments.py
```

**What it does:**
1. Runs all 12 experiments sequentially
2. Modifies config.py for each experiment
3. Restores original config after each run
4. Generates grid plots automatically
5. Shows summary of results

### Generate Plots Only

If you already have results:

```bash
python plot_grid_results.py
```

This searches for all `results_*` folders and generates grid plots.

### Run Specific Approach

Edit `run_all_experiments.py` and comment out unwanted approaches:

```python
all_experiments = [
    ("Linear SARSA", LINEAR_EXPERIMENTS),
    # ("Base DQN", BASE_DQN_EXPERIMENTS),  # Commented out
    # ("Rainbow DQN", RAINBOW_EXPERIMENTS),  # Commented out
]
```

---

## Results Structure

```
Kunfu_game_learner/
├── Linear_Approach/
│   └── results_linear_lr0.001_g0.9/
│       ├── training_log.csv
│       ├── rewards_*.png
│       └── ...
├── results_base_lr0.01_g0.9/
│   ├── training_log.csv
│   └── ...
├── Best_Approach/
│   └── results_rainbow_lr0.01_g0.9/
│       ├── training_log.csv
│       └── ...
├── linear_sarsa_grid.png      ← Grid comparison
├── base_dqn_grid.png           ← Grid comparison
└── rainbow_dqn_grid.png        ← Grid comparison
```

---

## Customizing Experiments

### Change Hyperparameters

Edit the experiment configurations in `run_all_experiments.py`:

```python
LINEAR_EXPERIMENTS = [
    {
        "name": "linear_custom",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.002,  # Your value
            "GAMMA": 0.95,           # Your value
            "HIDDEN_UNITS": "[512, 256]",  # Your architecture
        }
    },
    # ... more configs
]
```

### Add More Experiments

Just add more dictionaries to the experiment lists:

```python
LINEAR_EXPERIMENTS = [
    # ... existing 4 configs
    {
        "name": "linear_lr0.0005_g0.95",
        "folder": "Linear_Approach",
        "config": {
            "LEARNING_RATE": 0.0005,
            "GAMMA": 0.95,
        }
    },
]
```

### Change Training Duration

Modify `TOTAL_TIMESTEPS` in each approach's config.py:

```python
TOTAL_TIMESTEPS = 1000000  # Faster experiments (1M instead of 2.5M)
```

---

## Interpreting Results

### Grid Plots

**Top Row (Epsilon + Reward vs Steps):**
- Red line (left axis): Exploration rate decay
- Blue line (right axis): Average reward over training
- Shows how exploration decreases as learning progresses

**Bottom Row (Reward vs Episodes):**
- Shows learning progress in terms of episodes
- Easier to compare convergence speed

### What to Look For

✅ **Good configuration:**
- Smooth reward curve
- Steady improvement
- High final reward
- Low variance

⚠️ **Poor configuration:**
- Flat reward curve (not learning)
- High variance (unstable)
- Divergence (reward decreases)

### Comparing Approaches

**Linear SARSA:**
- Fastest training
- Lower final scores
- Good for quick baselines

**Base DQN:**
- Moderate training time
- Moderate scores
- Standard baseline

**Rainbow DQN:**
- Slower training
- Highest scores
- Best performance

---

## Troubleshooting

### Out of Memory

Reduce buffer size in config files:

```python
BUFFER_SIZE = 25000  # Even smaller
N_ENVS = 4           # Fewer parallel environments
```

### Experiments Taking Too Long

Reduce timesteps:

```python
TOTAL_TIMESTEPS = 1000000  # 1M instead of 2.5M
```

### Plot Generation Fails

Make sure you have results:

```bash
# Check for results folders
ls -d results_*
ls -d */results_*

# Manually generate plots
python plot_grid_results.py
```

### Experiment Fails

- Check error message
- Verify config.py syntax
- Ensure dependencies installed
- Check available memory

---

## Tips

### 1. Run Overnight
These experiments take 24+ hours. Start before bed:
```bash
nohup python run_all_experiments.py > experiments.log 2>&1 &
```

### 2. Monitor Progress
Check logs:
```bash
tail -f experiments.log
```

### 3. Resume Failed Experiments
The script can be interrupted. Just run again and skip completed experiments.

### 4. Compare Results
After all experiments, compare the three grid plots side-by-side to see which approach and hyperparameters work best.

### 5. Save Results
Copy important results to a backup folder:
```bash
mkdir experiment_results_backup
cp *_grid.png experiment_results_backup/
cp -r results_* experiment_results_backup/
```

---

## Expected Results

### Linear SARSA
- **Best config**: LR=0.001, γ=0.99
- **Expected score**: 8,000-12,000
- **Training time**: 6-8 hours total

### Base DQN
- **Best config**: LR=0.001, γ=0.99
- **Expected score**: 10,000-15,000
- **Training time**: 10-12 hours total

### Rainbow DQN
- **Best config**: LR=0.001, γ=0.99
- **Expected score**: 18,000-22,000
- **Training time**: 8-10 hours total

---

## Summary

1. **Run**: `python run_all_experiments.py`
2. **Wait**: 24-36 hours
3. **View**: Check `*_grid.png` files
4. **Analyze**: Compare hyperparameters and approaches
5. **Choose**: Pick best config for your use case

Happy experimenting! 🚀
