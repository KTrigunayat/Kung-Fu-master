# Quick Experiment Guide

## One Command to Rule Them All

```bash
python run_all_experiments.py
```

This runs **12 experiments** (4 configs × 3 approaches) and generates comparison plots.

---

## What You Get

### 3 Grid Plots (2×4 layout each)

1. **linear_sarsa_grid.png** - Linear SARSA with 4 hyperparameter combinations
2. **base_dqn_grid.png** - Base DQN with 4 hyperparameter combinations  
3. **rainbow_dqn_grid.png** - Rainbow DQN with 4 hyperparameter combinations

Each plot shows:
- **Top row**: Epsilon (red) + Reward (blue) vs Steps
- **Bottom row**: Reward vs Episodes

---

## Hyperparameter Combinations

### For Each Approach:
1. LR = 0.01, γ = 0.9
2. LR = 0.01, γ = 0.99
3. LR = 0.001, γ = 0.9
4. LR = 0.001, γ = 0.99

(Linear SARSA uses LR = 0.001 and 0.0001 instead)

---

## Time & Memory

- **Total time**: 24-36 hours
- **Memory**: ~3 GB per experiment (optimized for 8 GB RAM)
- **Buffer size**: 50,000 (reduced from 500,000)

---

## Quick Commands

```bash
# Run all experiments
python run_all_experiments.py

# Generate plots from existing results
python plot_grid_results.py

# Check progress
ls -d results_*
```

---

## What's Different from Before

### Memory Optimization ✅
- **Old**: BUFFER_SIZE = 500,000 (26 GB RAM needed)
- **New**: BUFFER_SIZE = 50,000 (3 GB RAM needed)
- **Works on**: 8 GB RAM systems

### Comprehensive Testing ✅
- **Old**: Manual config changes
- **New**: Automated 12 experiments

### Better Visualization ✅
- **Old**: Individual plots
- **New**: Grid plots matching reference image style

---

## Files Created

### Scripts
- `run_all_experiments.py` - Main experiment runner
- `plot_grid_results.py` - Plot generator

### Documentation
- `EXPERIMENT_RUNNER_GUIDE.md` - Detailed guide
- `QUICK_EXPERIMENT_GUIDE.md` - This file

### Results (after running)
- `linear_sarsa_grid.png`
- `base_dqn_grid.png`
- `rainbow_dqn_grid.png`
- 12 × `results_*` folders with individual results

---

## Expected Outcomes

| Approach | Best Config | Expected Score | Time |
|----------|-------------|----------------|------|
| Linear SARSA | LR=0.001, γ=0.99 | 8-12k | 6-8h |
| Base DQN | LR=0.001, γ=0.99 | 10-15k | 10-12h |
| Rainbow DQN | LR=0.001, γ=0.99 | 18-22k | 8-10h |

---

## Troubleshooting

**Out of memory?**
```python
# In config.py files
BUFFER_SIZE = 25000  # Even smaller
```

**Too slow?**
```python
# In config.py files
TOTAL_TIMESTEPS = 1000000  # 1M instead of 2.5M
```

**Want to test quickly?**
```python
# In config.py files
TOTAL_TIMESTEPS = 100000  # Just 100k for testing
```

---

## That's It!

Run the script, wait a day, get beautiful comparison plots. 🎨

For more details, see `EXPERIMENT_RUNNER_GUIDE.md`.
