# Troubleshooting Guide

## Common Issues and Solutions

### 1. ROM Not Found Error

**Error:**
```
Unable to find the game "KungFuMaster". Note: Gymnasium no longer distributes ROMs.
```

**Solution:**
```bash
# Install with ROM license acceptance
pip install gymnasium[atari,accept-rom-license]
```

**For Kaggle:** Already fixed in all notebooks - they install with `accept-rom-license`

---

### 2. FrameStackObservation AttributeError

**Error:**
```
AttributeError: module 'gymnasium.wrappers' has no attribute 'FrameStackObservation'
```

**Solution:**
Use `FrameStack` instead of `FrameStackObservation`:
```python
# Wrong
env = gym.wrappers.FrameStackObservation(env, 4)

# Correct
env = gym.wrappers.FrameStack(env, 4)
```

**Status:** Fixed in all notebooks

---

### 3. Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
# or
numpy._core._exceptions._ArrayMemoryError: Unable to allocate X GiB
```

**Solution:**
```python
# Reduce buffer size
BUFFER_SIZE = 25000  # Instead of 50000

# Reduce batch size
BATCH_SIZE = 16  # Instead of 32

# Reduce parallel environments
N_ENVS = 2  # Instead of 4 or 8
```

---

### 4. CUDA Not Available

**Error:**
```
Device: cpu
# (when you expected GPU)
```

**Solution for Kaggle:**
1. Click "Settings" (right sidebar)
2. Under "Accelerator", select "GPU T4 x2"
3. Click "Save"
4. Restart kernel

**Solution for Local:**
```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

---

### 5. Import Errors

**Error:**
```
ModuleNotFoundError: No module named 'gymnasium'
```

**Solution:**
```bash
# Install all dependencies
pip install -r requirements.txt

# Or manually
pip install gymnasium[atari,accept-rom-license] ale-py torch tqdm matplotlib pandas
```

---

### 6. Slow Training

**Issue:** Training taking too long

**Solutions:**

1. **Reduce timesteps:**
```python
TOTAL_TIMESTEPS = 100000  # Instead of 250000
```

2. **Increase parallel environments:**
```python
N_ENVS = 8  # Instead of 4
```

3. **Use speed mode (in All_Experiments notebook):**
```python
SPEED_MODE = "fast"  # Instead of "balanced"
```

4. **Enable GPU:**
Make sure `torch.cuda.is_available()` returns `True`

---

### 7. Kernel Timeout (Kaggle)

**Error:**
```
Kernel execution timed out (9 hours)
```

**Solution:**
```python
# Reduce total training time to fit in 9 hours
TOTAL_TIMESTEPS = 100000  # Faster
# Or
SPEED_MODE = "fast"  # In All_Experiments notebook
```

---

### 8. Poor Performance / Low Scores

**Issue:** Agent not learning well

**Solutions:**

1. **Check learning rate:**
```python
# Try different values
LEARNING_RATE = 0.001  # Standard
LEARNING_RATE = 0.0001  # If unstable
LEARNING_RATE = 0.01   # If too slow
```

2. **Train longer:**
```python
TOTAL_TIMESTEPS = 2500000  # Full training
```

3. **Check epsilon decay:**
```python
# Make sure agent explores enough initially
EPSILON_START = 1.0
EPSILON_END = 0.01
```

4. **Use replay buffer (for DQN):**
Make sure replay buffer is being used for image-based approaches

---

### 9. NaN Loss

**Error:**
```
loss: nan
```

**Solutions:**

1. **Reduce learning rate:**
```python
LEARNING_RATE = 0.0001  # Lower
```

2. **Add gradient clipping:**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
```

3. **Check for division by zero:**
Ensure normalization doesn't divide by zero

---

### 10. Environment Reset Error

**Error:**
```
Error during environment reset
```

**Solution:**
```python
# Make sure environment is created correctly
env = gym.make(ENV_ID, render_mode="rgb_array", obs_type="ram")  # For Linear
# or
env = gym.make(ENV_ID, render_mode="rgb_array", frameskip=1)  # For DQN
```

---

### 11. Checkpoint Loading Error

**Error:**
```
RuntimeError: Error loading checkpoint
```

**Solution:**
```python
# Load with map_location
model.load_state_dict(torch.load('model.pth', map_location=DEVICE))

# Or specify device explicitly
model.load_state_dict(torch.load('model.pth', map_location='cpu'))
```

---

### 12. TensorBoard Not Working

**Issue:** TensorBoard not showing data

**Solution:**
```bash
# Make sure logs are being written
ls results_best/tensorboard/

# Start TensorBoard with correct path
tensorboard --logdir=results_best/tensorboard

# Or for multiple runs
tensorboard --logdir=.
```

---

### 13. Plots Not Generating

**Issue:** No plots after training

**Solutions:**

1. **Check if training completed:**
Look for "✓ Training complete!" message

2. **Check if matplotlib is installed:**
```bash
pip install matplotlib pandas
```

3. **Run plot generation manually:**
```bash
python plot_grid_results.py
```

---

### 14. File Not Found

**Error:**
```
FileNotFoundError: training_log.csv
```

**Solution:**
Make sure training completed and check the correct folder:
```bash
# Check if file exists
ls results_*/training_log.csv

# Or in Python
import os
print(os.path.exists('results_best/training_log.csv'))
```

---

### 15. Version Conflicts

**Error:**
```
ImportError: cannot import name 'X' from 'Y'
```

**Solution:**
```bash
# Update all packages
pip install --upgrade gymnasium ale-py torch

# Or use specific versions
pip install gymnasium==0.29.1 ale-py==0.8.1
```

---

## Quick Diagnostic Commands

### Check Installation
```python
import torch
import gymnasium
import ale_py
print(f"PyTorch: {torch.__version__}")
print(f"Gymnasium: {gymnasium.__version__}")
print(f"ALE: {ale_py.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
```

### Check Memory
```python
import psutil
import torch
print(f"RAM: {psutil.virtual_memory().percent}%")
if torch.cuda.is_available():
    print(f"GPU Memory: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
```

### Test Environment
```python
import gymnasium as gym
env = gym.make("ALE/KungFuMaster-v5", render_mode="rgb_array", obs_type="ram")
state, info = env.reset()
print(f"State shape: {state.shape}")
print(f"Action space: {env.action_space.n}")
env.close()
print("✓ Environment working!")
```

---

## Getting Help

If you're still stuck:

1. **Check the documentation:**
   - `README.md` in each folder
   - `QUICK_REFERENCE.md` for quick tips
   - `FINAL_SUMMARY.md` for overview

2. **Review example outputs:**
   - Check if your output matches expected results
   - Compare with documented scores

3. **Start simple:**
   - Try `SPEED_MODE = "ultra_fast"` first
   - Use Linear SARSA (simplest approach)
   - Verify everything works before full training

4. **Check system requirements:**
   - Python 3.8+
   - 8+ GB RAM
   - GPU recommended but not required

---

## Prevention Tips

1. **Always test first:**
   ```python
   TOTAL_TIMESTEPS = 10000  # Quick test
   ```

2. **Monitor during training:**
   - Check progress bar
   - Watch average reward
   - Monitor loss values

3. **Save checkpoints:**
   Models are auto-saved, but verify they exist

4. **Use version control:**
   Keep track of what works

5. **Document changes:**
   Note which hyperparameters you tried

---

## Status Check

Before asking for help, verify:
- [ ] ROMs installed (`gymnasium[atari,accept-rom-license]`)
- [ ] GPU enabled (if using Kaggle)
- [ ] Correct wrapper names (`FrameStack` not `FrameStackObservation`)
- [ ] Enough memory (check with `psutil`)
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Correct Python version (3.8+)

---

## Summary

Most issues are solved by:
1. Installing ROMs: `pip install gymnasium[atari,accept-rom-license]`
2. Enabling GPU (Kaggle settings)
3. Reducing memory usage (smaller buffer/batch)
4. Using correct wrapper names (`FrameStack`)
5. Starting with fast mode for testing

If all else fails, start with the Linear SARSA notebook - it's the simplest and most reliable! 🚀
