# Quick Reference Card

## 🚀 Fastest Way to Start

### Kaggle (Recommended for Beginners)
```
1. Go to kaggle.com/code
2. Upload: All_Experiments_Kaggle.ipynb
3. Enable GPU
4. Change: SPEED_MODE = "fast"
5. Click "Run All"
6. Wait 2 hours
7. Download results
```

### Local
```bash
cd Best_Approach
pip install -r requirements.txt
python train.py
```

---

## ⚡ Speed Modes

| Mode | Time | Experiments | Timesteps |
|------|------|-------------|-----------|
| ultra_fast | 30 min | 3 | 25k |
| fast | 2 hours | 6 | 100k |
| balanced | 6 hours | 12 | 250k |
| full | 24 hours | 12 | 2.5M |

---

## 📊 Which Approach?

| Need | Use | Why |
|------|-----|-----|
| **Quick baseline** | Linear SARSA | Fastest (1h) |
| **Learning DQN** | Base DQN | Educational |
| **Best performance** | Rainbow DQN | State-of-art |
| **Compare all** | All_Experiments | Complete study |

---

## 🎯 Common Commands

### Run Experiments
```bash
# All 12 experiments
python run_all_experiments.py

# Generate plots only
python plot_grid_results.py

# Single approach
cd Best_Approach && python train.py
```

### Evaluate Model
```bash
python evaluate.py results/model.pth 10
```

### Monitor Training
```bash
tensorboard --logdir=results/tensorboard
```

---

## 🔧 Quick Fixes

### Out of Memory
```python
BUFFER_SIZE = 25000  # Reduce
N_ENVS = 4           # Reduce
```

### Too Slow
```python
TOTAL_TIMESTEPS = 100000  # Reduce
N_ENVS = 8                # Increase
```

### Test Quickly
```python
TOTAL_TIMESTEPS = 25000  # 30 min test
```

---

## 📁 Key Files

| File | Purpose |
|------|---------|
| `run_all_experiments.py` | Run all 12 experiments |
| `All_Experiments_Kaggle.ipynb` | Kaggle version |
| `TRAINING_TIME_OPTIMIZATION.md` | Speed guide |
| `FINAL_SUMMARY.md` | Complete overview |

---

## 🎓 Learning Order

1. Read `COMPARISON_OVERVIEW.md`
2. Try `Linear_SARSA_Kaggle.ipynb`
3. Run `All_Experiments_Kaggle.ipynb` (fast mode)
4. Analyze results
5. Try full training

---

## 📈 Expected Scores

| Approach | 100k steps | 1M steps | 2.5M steps |
|----------|------------|----------|------------|
| Linear | 3-5k | 6-8k | 8-12k |
| Base DQN | 4-6k | 8-12k | 10-15k |
| Rainbow | 6-10k | 12-18k | 18-22k |

---

## 💾 Output Files

After training:
- `*_model.pth` - Trained weights
- `*_results.csv` - Training logs
- `*_grid.png` - Comparison plots

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of memory | Reduce BUFFER_SIZE |
| CUDA error | Check GPU enabled |
| Slow training | Increase N_ENVS |
| Import error | pip install -r requirements.txt |

---

## 📞 Where to Look

| Question | File |
|----------|------|
| How to speed up? | TRAINING_TIME_OPTIMIZATION.md |
| Memory issues? | Best_Approach/MEMORY_OPTIMIZATION.md |
| Kaggle help? | kaggle_notebooks/README.md |
| Compare approaches? | ALL_APPROACHES_COMPARISON.md |
| Quick start? | Best_Approach/QUICKSTART.md |

---

## 🎯 One-Liners

```bash
# Fastest test (30 min)
# Set SPEED_MODE="ultra_fast" in notebook

# Quick comparison (2 hours)  
# Set SPEED_MODE="fast" in notebook

# Full study (24 hours)
python run_all_experiments.py

# Just Rainbow DQN
cd Best_Approach && python train.py
```

---

## ✅ Checklist

Before training:
- [ ] GPU enabled (Kaggle) or available (local)
- [ ] Dependencies installed
- [ ] Speed mode selected
- [ ] Enough disk space (~1 GB)
- [ ] Enough time (check speed mode)

After training:
- [ ] Check plots generated
- [ ] Download models
- [ ] Save CSV files
- [ ] Compare results

---

## 🚀 Pro Tips

1. **Start fast**: Use `ultra_fast` mode first
2. **Monitor**: Check TensorBoard during training
3. **Save often**: Models auto-saved, but check
4. **Compare**: Run all 3 approaches to see differences
5. **Document**: Keep notes on what works

---

## 📊 Quick Comparison

```
Performance:  Linear < Base < Rainbow
Speed:        Linear > Base > Rainbow  
Memory:       Linear < Base < Rainbow
Complexity:   Linear < Base < Rainbow
```

---

## 🎉 You're Ready!

Pick a mode, run training, get results. That's it! 🚀

For details, see FINAL_SUMMARY.md
