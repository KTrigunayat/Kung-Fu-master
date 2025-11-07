# Quick Start - Linear SARSA

## Installation (2 minutes)

```bash
cd Linear_Approach
pip install -r requirements.txt
```

## Training (1-2 hours)

```bash
python train.py
```

This will:
- Train SARSA agent for 2.5M timesteps
- Use RAM state (128 bytes) instead of images
- Update online (no replay buffer)
- Generate plots automatically

## What Makes This Different?

### State Representation
- **Other approaches**: 84x84x4 images → CNN
- **This approach**: 128-byte RAM → Linear network

### Algorithm
- **DQN**: Off-policy, uses max Q-value
- **SARSA**: On-policy, uses actual next action

### Network Size
- **DQN**: ~2-3 million parameters
- **SARSA**: ~35,000 parameters (100x smaller!)

## Expected Results

| Metric | Value |
|--------|-------|
| Training Time (GPU) | 1-2 hours |
| Training Time (CPU) | 4-6 hours |
| Expected Score | 8,000-12,000 |
| Model Size | 140 KB |

## Evaluation

```bash
python evaluate.py results_linear/kungfu_sarsa_final.pth 10
```

## Configuration

Quick tweaks in `config.py`:

```python
# Faster training
TOTAL_TIMESTEPS = 1000000  # 1M instead of 2.5M

# Bigger network
HIDDEN_UNITS = [512, 256]  # More capacity

# Slower learning
LEARNING_RATE = 0.0005     # More stable
```

## Advantages

✅ **Fast** - Simpler network, no image processing
✅ **Small** - 35k parameters vs 2-3M
✅ **Simple** - Easy to understand and modify
✅ **Efficient** - No replay buffer needed

## Disadvantages

❌ **Lower performance** - RAM has less info
❌ **Less sample efficient** - No experience replay
❌ **More variance** - Online updates

## When to Use

**Use Linear SARSA when:**
- Quick baseline needed
- Limited resources
- Small model size required
- Interpretability important

**Use DQN when:**
- Maximum performance needed
- GPU available
- Visual info critical

## Files Generated

```
results_linear/
├── rewards_SARSA_*.png      ← Reward curves
├── loss_SARSA_*.png         ← TD error
├── summary_SARSA_*.png      ← 4-panel overview
├── statistics_SARSA_*.txt   ← Detailed stats
└── kungfu_sarsa_final.pth   ← Trained model
```

## Next Steps

1. Train: `python train.py`
2. Check plots in `results_linear/`
3. Evaluate: `python evaluate.py results_linear/kungfu_sarsa_final.pth`
4. Compare with DQN approaches!

## Troubleshooting

**Low scores?**
- Increase `HIDDEN_UNITS = [512, 256, 128]`
- Train longer: `TOTAL_TIMESTEPS = 5000000`

**Unstable?**
- Lower `LEARNING_RATE = 0.0005`
- Slower decay: `EPSILON_DECAY_STEPS = 1000000`

**Too slow?**
- Reduce `N_ENVS = 4`
- Smaller network: `HIDDEN_UNITS = [128, 64]`

That's it! Simple, fast, and effective. 🚀
