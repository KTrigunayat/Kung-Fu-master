# Kung Fu Master - Linear SARSA Approach

This implementation uses **SARSA (State-Action-Reward-State-Action)** with linear function approximation on **RAM state** instead of image pixels.

## Key Differences from DQN Approaches

| Feature | DQN (Base/Best) | Linear SARSA |
|---------|-----------------|--------------|
| **Algorithm** | Off-policy Q-learning | On-policy SARSA |
| **State** | 84x84x4 images (CNN) | 128-byte RAM (Linear) |
| **Network** | Convolutional layers | Simple feedforward |
| **Parameters** | ~2-3 million | ~35,000 |
| **Memory** | Experience replay | Online learning |
| **Update** | Batch updates | Step-by-step |
| **Speed** | Slower (image processing) | Faster (RAM direct) |

## What is SARSA?

SARSA is an **on-policy** TD learning algorithm:
- **On-policy**: Learns the value of the policy being followed
- **Update rule**: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
- Uses the **next action** actually taken (not max Q-value)

### SARSA vs Q-Learning (DQN)

```
Q-Learning (off-policy):
  Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
                              ^^^
                         Uses max (greedy)

SARSA (on-policy):
  Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
                              ^^^
                    Uses actual next action
```

## RAM State Representation

Instead of processing 84x84 pixel images, we use Atari's **128-byte RAM**:
- Direct access to game state variables
- Position, score, enemy states, etc.
- Much smaller state space
- Faster processing
- No need for CNNs

## Network Architecture

```
Input: RAM (128 bytes)
   ↓
Linear(128 → 256)
   ↓
ReLU
   ↓
Linear(256 → 128)
   ↓
ReLU
   ↓
Linear(128 → 14 actions)
   ↓
Output: Q-values
```

**Total parameters: ~35,000** (vs 2-3 million for CNN-based DQN)

## Installation

```bash
cd Linear_Approach
pip install -r requirements.txt
```

## Usage

### Training
```bash
python train.py
```

Training will:
- Run for 2.5 million timesteps (~1-2 hours on GPU)
- Use RAM observations (no image processing)
- Update online (no replay buffer)
- Generate plots automatically at the end

### Evaluation
```bash
python evaluate.py results_linear/kungfu_sarsa_final.pth 10
```

## Expected Performance

### Training Time
- **GPU**: ~1-2 hours (faster than DQN due to simpler network)
- **CPU**: ~4-6 hours

### Expected Scores
- **Final Score**: 8,000 - 12,000
- **Best Score**: 10,000 - 15,000

**Note**: Lower than DQN approaches because:
1. RAM state has less information than images
2. Simpler network (linear vs CNN)
3. On-policy learning (more conservative)
4. No experience replay (less sample efficient)

## Advantages of Linear SARSA

✅ **Faster training** - Simpler network, no image processing
✅ **Less memory** - No replay buffer needed
✅ **Smaller model** - 35k vs 2-3M parameters
✅ **Online learning** - Immediate updates
✅ **Interpretable** - RAM state is more understandable
✅ **Good baseline** - Simple and effective

## Disadvantages

❌ **Lower performance** - RAM has less info than images
❌ **Less sample efficient** - No experience replay
❌ **More variance** - Online updates are noisier
❌ **On-policy** - Can't learn from old experiences

## Configuration

Edit `config.py` to adjust:

```python
# Network architecture
HIDDEN_UNITS = [256, 128]  # Hidden layer sizes

# Learning
LEARNING_RATE = 0.001      # Higher than DQN (simpler network)
GAMMA = 0.99               # Discount factor

# Exploration
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 500000

# Training
TOTAL_TIMESTEPS = 2500000  # 2.5 million steps
N_ENVS = 8                 # Parallel environments
```

## Files Generated

After training:
```
results_linear/
├── training_log.csv
├── checkpoints/
├── best_kungfu_sarsa_*.pth
├── kungfu_sarsa_final.pth
├── rewards_SARSA_*.png
├── loss_SARSA_*.png
├── epsilon_SARSA_*.png
├── summary_SARSA_*.png
└── statistics_SARSA_*.txt
```

## Comparison with Other Approaches

| Approach | Algorithm | State | Score | Training Time |
|----------|-----------|-------|-------|---------------|
| Base | DQN | Images | 10-15k | 3 hours |
| Best | Rainbow DQN | Images | 18-22k | 2 hours |
| **Linear** | **SARSA** | **RAM** | **8-12k** | **1-2 hours** |

## When to Use Linear SARSA

**Use this approach when:**
- You want a simple baseline
- Training time/resources are limited
- You need a small model size
- Interpretability is important
- RAM state is sufficient for your task

**Use DQN approaches when:**
- Maximum performance is needed
- You have GPU resources
- Visual information is critical
- Sample efficiency matters

## Technical Details

### SARSA Algorithm

```python
# Initialize Q-network
Q = LinearQNetwork()

# Select initial action
a = epsilon_greedy(Q(s))

for each step:
    # Take action, observe reward and next state
    s', r, done = env.step(a)
    
    # Select NEXT action (key difference from Q-learning)
    a' = epsilon_greedy(Q(s'))
    
    # SARSA update
    target = r + γ * Q(s', a')
    loss = (Q(s, a) - target)²
    
    # Update network
    Q.backward(loss)
    
    # Move to next state and action
    s = s'
    a = a'  # Use the action we already selected!
```

### Why RAM State?

Atari games expose 128 bytes of RAM containing:
- Player position and state
- Enemy positions and states
- Score and lives
- Power-ups and items
- Game-specific variables

This is often sufficient for good performance without needing to process images.

## Tips

1. **Adjust learning rate** if training is unstable
2. **Increase hidden units** for more capacity
3. **Tune epsilon decay** for better exploration
4. **Monitor TD error** to check learning progress

## Troubleshooting

**Low scores?**
- Increase `HIDDEN_UNITS` (e.g., [512, 256])
- Decrease `LEARNING_RATE` (e.g., 0.0005)
- Increase `TOTAL_TIMESTEPS`

**Training unstable?**
- Decrease `LEARNING_RATE`
- Increase `EPSILON_DECAY_STEPS`
- Add more hidden layers

**Too slow?**
- Reduce `N_ENVS` if CPU bottleneck
- Reduce `HIDDEN_UNITS` for faster forward pass

## References

- **SARSA**: Rummery & Niranjan (1994) - On-Line Q-Learning Using Connectionist Systems
- **RAM Learning**: Hausknecht & Stone (2015) - Deep Recurrent Q-Learning for Partially Observable MDPs
- **Linear Function Approximation**: Sutton & Barto (2018) - Reinforcement Learning: An Introduction

## Summary

Linear SARSA with RAM state provides:
- ✅ Simple and fast baseline
- ✅ Small model size
- ✅ Online learning
- ✅ Good interpretability
- ⚠️ Lower performance than image-based DQN

Perfect for quick experiments and understanding RL fundamentals!
