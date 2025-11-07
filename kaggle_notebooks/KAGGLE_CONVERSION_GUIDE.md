# Kaggle Conversion Guide

## Quick Conversion: Local Code → Kaggle Notebook

This guide shows how to convert the local Python files into Kaggle-compatible notebooks.

---

## Structure Mapping

### Local File Structure
```
Approach/
├── config.py
├── train.py
├── models/
│   └── network.py
├── agents/
│   └── agent.py
├── memory/
│   └── buffer.py
└── utils/
    └── wrapper.py
```

### Kaggle Notebook Structure
```
Notebook.ipynb
├── Cell 1: Dependencies
├── Cell 2: Config (config.py)
├── Cell 3: Network (models/*.py)
├── Cell 4: Agent + Memory (agents/*.py + memory/*.py)
├── Cell 5: Environment (utils/wrapper.py)
├── Cell 6: Training (train.py)
├── Cell 7: Execute
├── Cell 8: Plots
├── Cell 9: Stats
└── Cell 10: Save
```

---

## Conversion Steps

### Step 1: Create Notebook Shell

```json
{
 "cells": [],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

### Step 2: Add Cells

#### Cell 1: Dependencies
```python
!pip install gymnasium[atari] ale-py torch tqdm matplotlib pandas -q
```

#### Cell 2: Configuration
Copy entire `config.py` content, but:
- Remove `os.makedirs()` calls
- Remove file path definitions
- Keep only essential configs

#### Cell 3: Network Classes
Copy from `models/*.py`:
- Remove imports (add to cell top)
- Keep class definitions
- Add `print("✓ Network defined")`

#### Cell 4: Agent + Memory
Combine `agents/*.py` and `memory/*.py`:
- Memory class first
- Agent class second
- Remove cross-file imports

#### Cell 5: Environment
Copy `utils/wrapper.py`:
- Simplify to single function
- Remove unnecessary wrappers

#### Cell 6: Training Function
Copy `train.py`:
- Convert to function `train_agent()`
- Return DataFrame instead of CSV
- Use `tqdm.notebook` instead of `tqdm`
- Remove file I/O

#### Cell 7: Execute
```python
torch.manual_seed(42)
df_results, agent = train_agent()
```

#### Cell 8: Plots
```python
import matplotlib.pyplot as plt
# Plotting code
plt.show()
```

#### Cell 9: Statistics
```python
print("Statistics")
print(df_results.describe())
```

#### Cell 10: Save
```python
torch.save(agent.q_network.state_dict(), 'model.pth')
df_results.to_csv('results.csv')
```

---

## Key Modifications

### 1. Remove File I/O

**Before (Local):**
```python
with open(LOG_FILE, 'w') as f:
    writer = csv.writer(f)
    writer.writerow([...])
```

**After (Kaggle):**
```python
log_data = []
log_data.append({...})
df = pd.DataFrame(log_data)
```

### 2. Simplify Imports

**Before (Local):**
```python
from config import *
from models.q_network import QNetwork
from agents.dqn_agent import DQNAgent
```

**After (Kaggle):**
```python
# All classes defined in previous cells
# No imports needed
```

### 3. Use Notebook Progress Bars

**Before (Local):**
```python
from tqdm import tqdm
with tqdm(total=TOTAL_TIMESTEPS) as pbar:
```

**After (Kaggle):**
```python
from tqdm.notebook import tqdm
with tqdm(total=TOTAL_TIMESTEPS) as pbar:
```

### 4. Inline Plotting

**Before (Local):**
```python
plt.savefig('plot.png')
```

**After (Kaggle):**
```python
plt.show()  # Displays inline
```

### 5. Simplify Config

**Before (Local):**
```python
LOG_FOLDER = "results"
LOG_FILE = f"{LOG_FOLDER}/training_log.csv"
os.makedirs(LOG_FOLDER, exist_ok=True)
```

**After (Kaggle):**
```python
# Remove - not needed
```

---

## Example: Base DQN Conversion

### Cell 2: Config
```python
import torch

ENV_ID = "ALE/KungFuMaster-v5"
FRAME_WIDTH = 84
FRAME_HEIGHT = 84
N_ENVS = 8
FRAME_STACK_K = 4
FRAME_SKIP = 4

BUFFER_SIZE = 50000
BATCH_SIZE = 32
GAMMA = 0.99
LEARNING_RATE = 0.00025
TARGET_UPDATE_FREQ = 10000
TRAINING_STARTS = 10000
TOTAL_TIMESTEPS = 2500000

EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 1000000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
```

### Cell 3: Q-Network
```python
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, action_size):
        super(QNetwork, self).__init__()
        self.conv1 = nn.Conv2d(4, 32, 8, 4)
        self.conv2 = nn.Conv2d(32, 64, 4, 2)
        self.conv3 = nn.Conv2d(64, 64, 3, 1)
        self.fc1 = nn.Linear(3136, 512)
        self.fc2 = nn.Linear(512, action_size)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

print("✓ Q-Network defined")
```

### Cell 4: Replay Buffer + Agent
```python
import numpy as np
import random

class ReplayBuffer:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.ptr = 0
        self.size = 0
        self.states = np.empty((buffer_size, 4, 84, 84), dtype=np.uint8)
        self.actions = np.empty(buffer_size, dtype=np.int64)
        self.rewards = np.empty(buffer_size, dtype=np.float32)
        self.next_states = np.empty((buffer_size, 4, 84, 84), dtype=np.uint8)
        self.dones = np.empty(buffer_size, dtype=np.bool_)
    
    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)
    
    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        states = self.states[indices].astype(np.float32) / 255.0
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_states = self.next_states[indices].astype(np.float32) / 255.0
        dones = self.dones[indices]
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return self.size

class DQNAgent:
    def __init__(self, action_size, buffer_size, lr):
        self.action_size = action_size
        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE
        self.update_count = 0
        
        self.q_network = QNetwork(action_size).to(DEVICE)
        self.target_network = QNetwork(action_size).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size)
    
    def act(self, state, epsilon):
        if random.random() < epsilon:
            return np.random.randint(self.action_size)
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(DEVICE)
        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        self.q_network.train()
        return q_values.argmax().item()
    
    def save_step(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)
    
    def learn(self):
        if len(self.memory) < self.batch_size:
            return 0.0
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.from_numpy(states).float().to(DEVICE)
        actions = torch.from_numpy(actions).long().to(DEVICE)
        rewards = torch.from_numpy(rewards).float().to(DEVICE)
        next_states = torch.from_numpy(next_states).float().to(DEVICE)
        dones = torch.from_numpy(dones).float().to(DEVICE)
        
        q_currents = self.q_network(states).gather(1, actions.unsqueeze(-1))
        
        with torch.no_grad():
            q_targets_next = self.target_network(next_states).max(1)[0].unsqueeze(-1)
        
        q_targets = rewards.unsqueeze(-1) + (self.gamma * q_targets_next * (1 - dones.unsqueeze(-1)))
        
        loss = F.mse_loss(q_currents, q_targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.update_count += 1
        if self.update_count % TARGET_UPDATE_FREQ == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return loss.item()

print("✓ Replay Buffer and DQN Agent defined")
```

---

## Testing Your Notebook

### Quick Test (5 minutes)
```python
TOTAL_TIMESTEPS = 10000  # Very short
```

### Medium Test (30 minutes)
```python
TOTAL_TIMESTEPS = 100000  # Short
```

### Full Training (2-3 hours)
```python
TOTAL_TIMESTEPS = 2500000  # Full
```

---

## Common Issues

### 1. Import Errors
**Problem:** `ImportError: cannot import name 'X'`
**Solution:** Copy the class definition into the notebook

### 2. File Not Found
**Problem:** `FileNotFoundError: 'config.py'`
**Solution:** Don't import from files, define in cells

### 3. Memory Error
**Problem:** `RuntimeError: CUDA out of memory`
**Solution:** Reduce `BUFFER_SIZE` and `BATCH_SIZE`

### 4. Slow Progress Bars
**Problem:** Progress bar not updating
**Solution:** Use `tqdm.notebook` instead of `tqdm`

---

## Checklist

Before uploading to Kaggle:

- [ ] All imports at top of cells
- [ ] No file I/O (use DataFrames)
- [ ] Use `tqdm.notebook`
- [ ] Use `plt.show()` not `plt.savefig()`
- [ ] Remove `os.makedirs()`
- [ ] Set `BUFFER_SIZE = 50000` or less
- [ ] Test with small `TOTAL_TIMESTEPS` first
- [ ] Add markdown cells with explanations
- [ ] Include title and description

---

## Summary

**Conversion Process:**
1. Copy code from local files
2. Combine into notebook cells
3. Remove file I/O
4. Simplify imports
5. Use notebook-friendly features
6. Test with small timesteps
7. Upload to Kaggle
8. Enable GPU
9. Run full training

**Result:** Self-contained, reproducible notebook that runs on Kaggle! 🎉
