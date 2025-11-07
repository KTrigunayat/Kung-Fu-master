# Quick Start Guide

## Installation (5 minutes)

1. **Navigate to the folder:**
```bash
cd Best_Approach
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **[Optional] GPU Support:**
```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## Training (Recommended)

### Start Training
```bash
python train.py
```

This will:
- Train for 2.5 million timesteps (~2-3 hours on GPU, ~12+ hours on CPU)
- Save best models automatically
- Log to TensorBoard and CSV
- Create checkpoints every 100k steps
- **Automatically generate plots and statistics at the end!**

Generated files in results folder:
- `rewards_*.png` - Reward curves over training
- `loss_*.png` - Loss curves
- `summary_*.png` - Combined 4-panel overview
- `statistics_*.txt` - Detailed training statistics

### Monitor Progress
Open a new terminal and run:
```bash
tensorboard --logdir=results_best/tensorboard
```
Then visit: http://localhost:6006

### Resume Training
If training is interrupted, edit `train.py` line 165:
```python
train_agent(resume_from="results_best/checkpoints/checkpoint_step_1000000.pth")
```

## Comparing Different Hyperparameters

### Quick Comparison
1. Train with default settings: `python train.py`
2. Modify hyperparameters in `config.py` (e.g., change `LEARNING_RATE = 0.0005`)
3. Train again: `python train.py`
4. Compare results: `python plot_comparison.py`

This generates side-by-side comparison plots!

### Automated Experiments
Run multiple experiments automatically:
```bash
python run_experiments.py
```
This trains 5 different configurations and generates comparison plots.

## Evaluation

### Test a Trained Model
```bash
python evaluate.py results_best/kungfu_rainbow_final.pth 10
```

This runs 10 episodes and shows statistics.

## Manual Play

Want to try the game yourself?
```bash
python base_game_ui.py
```

**Controls:**
- W/A/S/D: Move
- Q/E: Fire left/right
- R: Reset
- X: Quit

## Configuration

Edit `config.py` to customize:

```python
# Quick tweaks for faster testing
TOTAL_TIMESTEPS = 1000000  # Reduce for quick test
N_ENVS = 4                 # Reduce if low on CPU cores
BATCH_SIZE = 32            # Reduce if out of memory

# Disable features to compare
USE_DOUBLE_DQN = False     # Test standard DQN
USE_NOISY_NETS = False     # Use epsilon-greedy instead
USE_PER = False            # Use uniform sampling
```

## Expected Timeline

| Hardware | Training Time | Expected Score |
|----------|---------------|----------------|
| RTX 3080 | 2-3 hours | 20,000+ |
| GTX 1060 | 4-5 hours | 20,000+ |
| CPU only | 12+ hours | 15,000+ |

## Troubleshooting

**Out of memory?**
```python
# In config.py
BUFFER_SIZE = 50000  # Reduce buffer size (most important!)
BATCH_SIZE = 32
N_ENVS = 4
USE_PER = False
```
See `MEMORY_OPTIMIZATION.md` for detailed guide.

**Training too slow?**
```python
# In config.py
N_ENVS = 16  # If you have many CPU cores
USE_AMP = True  # If you have GPU
```

**Want faster results?**
```python
# In config.py
TOTAL_TIMESTEPS = 500000  # 5x faster, lower performance
```

## File Structure

```
Best_Approach/
├── train.py              ← Start here
├── evaluate.py           ← Test trained models
├── base_game_ui.py       ← Play manually
├── config.py             ← Adjust settings
├── requirements.txt      ← Dependencies
├── README.md             ← Full documentation
└── QUICKSTART.md         ← This file
```

## Next Steps

1. **Start training:** `python train.py`
2. **Monitor progress:** `tensorboard --logdir=results_best/tensorboard`
3. **Wait for good results:** Check TensorBoard for average reward > 20,000
4. **Evaluate:** `python evaluate.py results_best/best_kungfu_rainbow_*.pth`

## Tips

- Training improves significantly after 2-3 million steps
- Best models are saved automatically when performance improves
- Use Ctrl+C to stop training safely (saves checkpoint)
- Compare with base implementation in parent folder

## Need Help?

Check the full README.md for:
- Detailed algorithm explanations
- Hyperparameter tuning guide
- Performance optimization tips
- Comparison with base implementation
