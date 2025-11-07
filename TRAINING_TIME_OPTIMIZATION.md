# Training Time Optimization Guide

## Quick Wins (Immediate Impact)

### 1. Reduce Total Timesteps ⚡ **FASTEST**
**Impact**: Directly proportional reduction

```python
# Current (in All_Experiments notebook)
TOTAL_TIMESTEPS = 250000  # ~6 hours for 12 experiments

# Options:
TOTAL_TIMESTEPS = 100000  # ~2.4 hours (60% faster)
TOTAL_TIMESTEPS = 50000   # ~1.2 hours (80% faster)
TOTAL_TIMESTEPS = 25000   # ~36 minutes (90% faster)
```

**Trade-off**: Lower final performance, but still shows trends

---

### 2. Reduce Number of Experiments
**Impact**: Linear reduction

```python
# Run only 2 configs per approach instead of 4
EXPERIMENTS = {
    'linear': [
        {'name': 'linear_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
        {'name': 'linear_lr0.0001_g0.99', 'lr': 0.0001, 'gamma': 0.99},
    ],
    'base_dqn': [
        {'name': 'base_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
        {'name': 'base_lr0.01_g0.99', 'lr': 0.01, 'gamma': 0.99},
    ],
    'rainbow': [
        {'name': 'rainbow_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
        {'name': 'rainbow_lr0.01_g0.99', 'lr': 0.01, 'gamma': 0.99},
    ]
}
# 6 experiments instead of 12 = 50% faster
```

---

### 3. Increase Parallel Environments
**Impact**: ~20-40% faster

```python
# Current
N_ENVS = 4

# Faster (if you have CPU cores)
N_ENVS = 8   # ~30% faster
N_ENVS = 16  # ~50% faster (needs good CPU)
```

**Note**: Diminishing returns after 8-16 envs

---

### 4. Skip Logging
**Impact**: ~5-10% faster

```python
# Current
LOG_EVERY_N_STEPS = 1000

# Faster
LOG_EVERY_N_STEPS = 5000   # Log less frequently
LOG_EVERY_N_STEPS = 10000  # Even less
```

---

### 5. Simplify Networks
**Impact**: ~20-30% faster

```python
# For DQN/Rainbow - smaller network
class QNetwork(nn.Module):
    def __init__(self, action_size):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 16, 8, 4)  # 32 -> 16 filters
        self.conv2 = nn.Conv2d(16, 32, 4, 2) # 64 -> 32 filters
        self.conv3 = nn.Conv2d(32, 32, 3, 1) # 64 -> 32 filters
        self.fc1 = nn.Linear(1568, 256)      # 512 -> 256 units
        self.fc2 = nn.Linear(256, action_size)
```

---

## Recommended Configurations

### Ultra-Fast Test (30 minutes)
```python
TOTAL_TIMESTEPS = 25000
N_ENVS = 8
LOG_EVERY_N_STEPS = 5000

# Run only 1 config per approach
EXPERIMENTS = {
    'linear': [{'name': 'linear_test', 'lr': 0.001, 'gamma': 0.99}],
    'base_dqn': [{'name': 'base_test', 'lr': 0.001, 'gamma': 0.99}],
    'rainbow': [{'name': 'rainbow_test', 'lr': 0.001, 'gamma': 0.99}]
}
```

### Fast Test (2 hours)
```python
TOTAL_TIMESTEPS = 100000
N_ENVS = 8
LOG_EVERY_N_STEPS = 2000

# Run 2 configs per approach
EXPERIMENTS = {
    'linear': [
        {'name': 'linear_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
        {'name': 'linear_lr0.0001_g0.99', 'lr': 0.0001, 'gamma': 0.99},
    ],
    # ... (2 per approach)
}
```

### Balanced (6 hours)
```python
TOTAL_TIMESTEPS = 250000  # Current default
N_ENVS = 8
LOG_EVERY_N_STEPS = 1000

# All 12 experiments
```

### Full Training (24 hours)
```python
TOTAL_TIMESTEPS = 2500000  # 10x longer
N_ENVS = 8
LOG_EVERY_N_STEPS = 1000

# All 12 experiments
```

---

## Advanced Optimizations

### 6. Use Mixed Precision Training
**Impact**: ~30-50% faster on modern GPUs

```python
# Add to training function
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# In training loop:
with autocast():
    q_current = q_net(state_t).gather(1, actions_t.unsqueeze(-1))
    with torch.no_grad():
        q_next = q_net(next_state_t).max(1)[0].unsqueeze(-1)
    q_target = rewards_t.unsqueeze(-1) + exp_config['gamma'] * q_next * (1 - dones_t.unsqueeze(-1))
    loss = F.mse_loss(q_current, q_target)

optimizer.zero_grad()
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

### 7. Reduce Frame Processing
**Impact**: ~20-30% faster for image-based approaches

```python
# Smaller image size
def make_env():
    e = gym.make(ENV_ID, render_mode="rgb_array", frameskip=1)
    e = gym.wrappers.AtariPreprocessing(
        e, 
        frame_skip=4, 
        grayscale_obs=True, 
        scale_obs=True,
        screen_size=64,  # 84 -> 64 (smaller)
        terminal_on_life_loss=True
    )
    e = gym.wrappers.FrameStackObservation(e, 4)
    return e

# Update network input size accordingly
```

---

### 8. Skip Rainbow for Testing
**Impact**: Rainbow is slowest due to noisy networks

```python
# Test with only Linear and Base DQN first
EXPERIMENTS = {
    'linear': [...],
    'base_dqn': [...],
    # 'rainbow': [...]  # Skip for now
}
# 33% faster (8 experiments instead of 12)
```

---

### 9. Batch Updates Less Frequently
**Impact**: ~10-20% faster

```python
# Update every N steps instead of every step
UPDATE_FREQUENCY = 4  # Update every 4 steps

# In training loop:
if step % UPDATE_FREQUENCY == 0:
    # Do Q-learning update
    ...
```

---

### 10. Use Simpler Epsilon Schedule
**Impact**: ~5% faster

```python
# Current: calculated every step
epsilon = max(0.01, 1.0 - step / (TOTAL_TIMESTEPS * 0.4))

# Faster: pre-computed
epsilon_schedule = np.linspace(1.0, 0.01, TOTAL_TIMESTEPS // N_ENVS)
epsilon = epsilon_schedule[step // N_ENVS]
```

---

## Time Comparison Table

| Configuration | Timesteps | Experiments | Time | Quality |
|---------------|-----------|-------------|------|---------|
| **Ultra-Fast** | 25k | 3 | 30 min | Low |
| **Fast Test** | 50k | 6 | 1.5 hours | Medium-Low |
| **Quick** | 100k | 6 | 2.5 hours | Medium |
| **Balanced** | 250k | 12 | 6 hours | Good |
| **Full** | 1M | 12 | 24 hours | Very Good |
| **Complete** | 2.5M | 12 | 60 hours | Excellent |

---

## Kaggle-Specific Optimizations

### Use Kaggle's GPU Efficiently

```python
# Check GPU is being used
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {DEVICE}")

# Monitor GPU usage
!nvidia-smi
```

### Kaggle Time Limits
- **Free tier**: 9 hours per session
- **Strategy**: Run experiments that fit within 9 hours

```python
# For 9-hour limit, use:
TOTAL_TIMESTEPS = 500000  # ~12 hours for 12 experiments
# Or reduce to 8 experiments:
TOTAL_TIMESTEPS = 750000  # ~18 hours for 8 experiments
```

---

## Recommended Approach

### Phase 1: Quick Test (30 min)
```python
TOTAL_TIMESTEPS = 25000
N_ENVS = 8
# Run 1 config per approach (3 total)
```
**Goal**: Verify code works, see trends

### Phase 2: Fast Comparison (2 hours)
```python
TOTAL_TIMESTEPS = 100000
N_ENVS = 8
# Run 2 configs per approach (6 total)
```
**Goal**: Compare hyperparameters

### Phase 3: Full Training (overnight)
```python
TOTAL_TIMESTEPS = 1000000
N_ENVS = 8
# Run all 12 experiments
```
**Goal**: Get publication-quality results

---

## Code Snippet: Fast Configuration

Add this cell at the beginning of the notebook:

```python
# ========================================
# SPEED CONFIGURATION
# ========================================
SPEED_MODE = "fast"  # Options: "ultra_fast", "fast", "balanced", "full"

if SPEED_MODE == "ultra_fast":
    TOTAL_TIMESTEPS = 25000
    N_ENVS = 8
    LOG_EVERY_N_STEPS = 5000
    # Reduce experiments to 3
    EXPERIMENTS = {
        'linear': [{'name': 'linear_test', 'lr': 0.001, 'gamma': 0.99}],
        'base_dqn': [{'name': 'base_test', 'lr': 0.001, 'gamma': 0.99}],
        'rainbow': [{'name': 'rainbow_test', 'lr': 0.001, 'gamma': 0.99}]
    }
    print("⚡ ULTRA FAST MODE: ~30 minutes")

elif SPEED_MODE == "fast":
    TOTAL_TIMESTEPS = 100000
    N_ENVS = 8
    LOG_EVERY_N_STEPS = 2000
    # Keep 2 configs per approach (6 total)
    EXPERIMENTS = {
        'linear': [
            {'name': 'linear_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
            {'name': 'linear_lr0.0001_g0.99', 'lr': 0.0001, 'gamma': 0.99},
        ],
        'base_dqn': [
            {'name': 'base_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
            {'name': 'base_lr0.01_g0.99', 'lr': 0.01, 'gamma': 0.99},
        ],
        'rainbow': [
            {'name': 'rainbow_lr0.001_g0.99', 'lr': 0.001, 'gamma': 0.99},
            {'name': 'rainbow_lr0.01_g0.99', 'lr': 0.01, 'gamma': 0.99},
        ]
    }
    print("⚡ FAST MODE: ~2 hours")

elif SPEED_MODE == "balanced":
    TOTAL_TIMESTEPS = 250000
    N_ENVS = 8
    LOG_EVERY_N_STEPS = 1000
    # All 12 experiments (defined below)
    print("⚖️ BALANCED MODE: ~6 hours")

else:  # full
    TOTAL_TIMESTEPS = 2500000
    N_ENVS = 8
    LOG_EVERY_N_STEPS = 1000
    # All 12 experiments
    print("🔥 FULL MODE: ~24 hours")

print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
print(f"Parallel envs: {N_ENVS}")
print(f"Experiments: {sum(len(v) for v in EXPERIMENTS.values())}")
```

---

## Summary

**Fastest Options (Pick 1-3):**
1. ⚡ Reduce `TOTAL_TIMESTEPS` to 50k-100k (80% faster)
2. ⚡ Run fewer experiments (6 instead of 12)
3. ⚡ Increase `N_ENVS` to 8-16
4. ⚡ Skip Rainbow experiments for initial testing

**Best Balance:**
- `TOTAL_TIMESTEPS = 250000` (current default)
- `N_ENVS = 8`
- All 12 experiments
- **Total time: ~6 hours**

**For Quick Testing:**
- `TOTAL_TIMESTEPS = 50000`
- `N_ENVS = 8`
- 6 experiments (2 per approach)
- **Total time: ~1.5 hours**

The key is to start with fast configurations to verify everything works, then gradually increase timesteps for better results! 🚀
