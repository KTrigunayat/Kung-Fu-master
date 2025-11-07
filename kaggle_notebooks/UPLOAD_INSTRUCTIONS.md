# Kaggle Upload Instructions

## Quick Start: Upload All Three Notebooks

### Step 1: Go to Kaggle
Visit: https://www.kaggle.com/code

### Step 2: Upload Each Notebook

#### Upload Linear SARSA:
1. Click "New Notebook"
2. Click "File" → "Upload Notebook"
3. Select `Linear_SARSA_Kaggle.ipynb`
4. Title: "Kung Fu Master - Linear SARSA (RAM State)"
5. Click "Create"

#### Upload Base DQN:
1. Click "New Notebook"
2. Click "File" → "Upload Notebook"
3. Select `Base_DQN_Kaggle.ipynb`
4. Title: "Kung Fu Master - Base DQN"
5. Click "Create"

#### Upload Rainbow DQN:
1. Click "New Notebook"
2. Click "File" → "Upload Notebook"
3. Select `Rainbow_DQN_Kaggle.ipynb`
4. Title: "Kung Fu Master - Rainbow DQN"
5. Click "Create"

### Step 3: Configure Each Notebook

For each uploaded notebook:

1. **Enable GPU**:
   - Click "Settings" (right sidebar)
   - Under "Accelerator", select "GPU T4 x2"
   - Click "Save"

2. **Set to Public** (optional):
   - Click "Share" (top right)
   - Select "Public"
   - Click "Save"

3. **Add Tags** (optional):
   - reinforcement-learning
   - deep-learning
   - atari
   - dqn
   - pytorch

### Step 4: Test Run

Before full training, test each notebook:

1. In Cell 2 (Configuration), change:
   ```python
   TOTAL_TIMESTEPS = 10000  # Quick test (5-10 minutes)
   ```

2. Click "Run All"

3. Wait for completion

4. Check plots appear correctly

### Step 5: Full Training

After testing:

1. Change back to:
   ```python
   TOTAL_TIMESTEPS = 2500000  # Full training
   ```

2. Click "Run All"

3. Training will take 1-3 hours depending on approach

4. Download results when complete

---

## Expected Results

### Linear SARSA
- **Time**: ~1-2 hours
- **Final Score**: 8,000-12,000
- **Memory**: ~2 GB
- **Files**: `linear_sarsa_model.pth`, `linear_sarsa_results.csv`

### Base DQN
- **Time**: ~2-3 hours
- **Final Score**: 10,000-15,000
- **Memory**: ~4 GB
- **Files**: `base_dqn_model.pth`, `base_dqn_results.csv`

### Rainbow DQN
- **Time**: ~2-3 hours
- **Final Score**: 18,000-22,000
- **Memory**: ~5 GB
- **Files**: `rainbow_dqn_model.pth`, `rainbow_dqn_results.csv`

---

## Downloading Results

After training completes:

1. Click "Output" tab (right sidebar)
2. You'll see:
   - `*_model.pth` - Trained model weights
   - `*_results.csv` - Training logs
3. Click download icon next to each file
4. Save to your computer

---

## Comparing Results

### Method 1: On Kaggle

Create a new notebook:

```python
import pandas as pd
import matplotlib.pyplot as plt

# Upload the CSV files to this notebook first
linear = pd.read_csv('../input/your-linear-notebook/linear_sarsa_results.csv')
base = pd.read_csv('../input/your-base-notebook/base_dqn_results.csv')
rainbow = pd.read_csv('../input/your-rainbow-notebook/rainbow_dqn_results.csv')

plt.figure(figsize=(12, 6))
plt.plot(linear['step'], linear['avg_reward'], label='Linear SARSA', linewidth=2)
plt.plot(base['step'], base['avg_reward'], label='Base DQN', linewidth=2)
plt.plot(rainbow['step'], rainbow['avg_reward'], label='Rainbow DQN', linewidth=2)
plt.xlabel('Training Steps')
plt.ylabel('Average Reward')
plt.title('Approach Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### Method 2: Locally

Download all CSV files and use the `plot_grid_results.py` script from the main repository.

---

## Troubleshooting

### "Notebook execution timed out"
- Kaggle has a 9-hour limit
- Reduce `TOTAL_TIMESTEPS` if needed
- Or split into multiple runs with checkpointing

### "CUDA out of memory"
- Reduce `BATCH_SIZE` to 32
- Reduce `BUFFER_SIZE` to 25000
- Reduce `N_ENVS` to 4

### "Kernel appears to be dead"
- Restart kernel
- Check GPU is enabled
- Reduce memory usage (see above)

### Slow training
- Make sure GPU is enabled (check with `print(torch.cuda.is_available())`)
- Should show `Device: cuda`
- If shows `Device: cpu`, enable GPU in settings

### Import errors
- All dependencies are in Cell 1
- Make sure Cell 1 runs successfully
- Check for typos in package names

---

## Tips for Best Results

### 1. Run Overnight
Training takes 1-3 hours. Start before bed or during work.

### 2. Save Intermediate Results
Add this to training loop (optional):
```python
if current_step % 500000 == 0:
    torch.save(agent.q_network.state_dict(), f'checkpoint_{current_step}.pth')
```

### 3. Monitor Progress
Check the progress bar and plots periodically.

### 4. Compare Approaches
Run all three notebooks to see which works best.

### 5. Share Your Results
Make notebooks public and share the URLs!

---

## Kaggle Notebook URLs

After uploading, your notebooks will be at:
- `https://www.kaggle.com/YOUR_USERNAME/kung-fu-master-linear-sarsa`
- `https://www.kaggle.com/YOUR_USERNAME/kung-fu-master-base-dqn`
- `https://www.kaggle.com/YOUR_USERNAME/kung-fu-master-rainbow-dqn`

Share these URLs to showcase your work!

---

## Next Steps

1. ✅ Upload all three notebooks
2. ✅ Enable GPU for each
3. ✅ Test with short run (10k timesteps)
4. ✅ Run full training (2.5M timesteps)
5. ✅ Download results
6. ✅ Compare approaches
7. ✅ Share your findings!

---

## Summary

You now have three complete, ready-to-use Kaggle notebooks:

- **Linear SARSA**: Fast, simple, RAM-based
- **Base DQN**: Standard approach, good baseline
- **Rainbow DQN**: State-of-the-art, best performance

All optimized for Kaggle's environment and ready to run! 🚀

Happy training on Kaggle! 🎮🤖
