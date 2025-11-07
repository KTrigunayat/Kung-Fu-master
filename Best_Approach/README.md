# Kung Fu Master - Best Approach (Rainbow DQN)

This is an **improved implementation** of DQN with state-of-the-art enhancements for training an AI agent to play Kung Fu Master.

## Key Improvements Over Base Implementation

### Algorithm Enhancements
- ✅ **Double DQN**: Reduces overestimation bias in Q-value learning
- ✅ **Dueling Network**: Separates value and advantage streams for better learning
- ✅ **Prioritized Experience Replay (PER)**: Samples important transitions more frequently
- ✅ **Noisy Networks**: Learnable exploration instead of epsilon-greedy
- ✅ **N-Step Returns**: Uses 3-step TD targets for better credit assignment
- ✅ **Soft Target Updates**: Polyak averaging for smoother target network updates

### Training Improvements
- ✅ **Gradient Clipping**: Prevents exploding gradients (max norm = 10.0)
- ✅ **Reward Clipping**: Normalizes rewards to [-1, 1]
- ✅ **Batch Normalization**: Added to convolutional layers
- ✅ **Larger Network**: Increased FC units from 512 to 1024
- ✅ **Better Hyperparameters**: Optimized learning rate (0.00025), batch size (64)
- ✅ **Mixed Precision Training (AMP)**: Faster training on GPU
- ✅ **Learning Rate Scheduler**: Adaptive LR based on performance

### Infrastructure
- ✅ **TensorBoard Logging**: Real-time visualization of training metrics
- ✅ **Checkpoint System**: Resume training from any point
- ✅ **Fixed Frame Stacking**: Consistent 4-frame stacking throughout
- ✅ **Better Progress Tracking**: Enhanced logging with learning rate monitoring

## Installation

```bash
cd Best_Approach
pip install -r requirements.txt
```

### (Optional) GPU Support
```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## Usage

### Training
```bash
python train.py
```

After training completes, plots and statistics are automatically generated in the results folder!

### Resume Training from Checkpoint
Edit `train.py` and uncomment:
```python
train_agent(resume_from="results_best/checkpoints/checkpoint_step_1000000.pth")
```

### Monitor Training with TensorBoard
```bash
tensorboard --logdir=results_best/tensorboard
```
Then open http://localhost:6006 in your browser.

### Compare Multiple Runs
After training with different hyperparameters:
```bash
python plot_comparison.py
```
This generates comparison plots showing all training runs side-by-side.

### Run Hyperparameter Experiments
Automatically run multiple experiments with different configurations:
```bash
python run_experiments.py
```
This will train multiple models and generate comparison plots automatically.

### Manual Play
```bash
python base_game_ui.py
```

## Configuration

All hyperparameters are in `config.py`. Key settings:

```python
# Algorithm toggles
USE_DOUBLE_DQN = True
USE_DUELING_DQN = True
USE_NOISY_NETS = True
USE_PER = True
USE_AMP = True

# Hyperparameters
LEARNING_RATE = 0.00025
BATCH_SIZE = 64
N_STEP = 3
GAMMA = 0.99
```

## Project Structure

```
Best_Approach/
├── agents/
│   └── dqn_agent.py          # Enhanced DQN agent with all improvements
├── models/
│   ├── q_network.py          # Dueling network with batch norm
│   └── noisy_linear.py       # Noisy linear layers for exploration
├── memory/
│   ├── prioritized_replay_buffer.py  # PER with sum tree
│   └── replay_buffer.py      # Standard uniform buffer (for comparison)
├── utils/
│   └── wrapper.py            # Environment preprocessing
├── config.py                 # All hyperparameters and settings
├── train.py                  # Main training loop with checkpointing
├── base_game_ui.py           # Manual play interface
├── requirements.txt
└── README.md
```

## Expected Performance

This implementation should achieve:
- **Faster convergence**: 2-3x faster than base implementation
- **Higher final score**: Better asymptotic performance
- **More stable training**: Reduced variance in learning curves
- **Better sample efficiency**: Learns more from each experience

## Monitoring Training

### TensorBoard Metrics
- `Reward/Episode`: Per-episode rewards
- `Reward/Average_100`: Rolling 100-episode average
- `Training/Loss`: TD loss over time
- `Training/Epsilon`: Exploration rate (if not using noisy nets)
- `Training/Learning_Rate`: Current learning rate

### CSV Logs
Training metrics are also saved to `results_best/training_log.csv` for offline analysis.

## Checkpoints

Checkpoints are automatically saved:
- **Best model**: When 100-episode average improves
- **Periodic**: Every 100,000 steps
- **Final**: At training completion or interruption

Resume from any checkpoint to continue training.

## Comparison with Base Implementation

| Feature | Base | Best Approach |
|---------|------|---------------|
| Algorithm | Standard DQN | Rainbow DQN |
| Network | Basic CNN | Dueling + BatchNorm |
| Exploration | Epsilon-greedy | Noisy Networks |
| Memory | Uniform sampling | Prioritized replay |
| Returns | 1-step | 3-step |
| Target Update | Hard (10k steps) | Soft (every step) |
| Gradient Clipping | ❌ | ✅ |
| Mixed Precision | ❌ | ✅ |
| Checkpointing | Basic | Full resume support |
| Logging | CSV only | CSV + TensorBoard |
| Learning Rate | Fixed | Adaptive scheduler |

## Tips for Best Results

1. **Use GPU**: Training is significantly faster with CUDA
2. **Monitor TensorBoard**: Watch for overfitting or instability
3. **Adjust hyperparameters**: Tune based on your hardware and time constraints
4. **Save checkpoints**: Don't lose progress from long training runs
5. **Compare configurations**: Try disabling features to see their impact

## Troubleshooting

**Out of memory?**
- Reduce `BATCH_SIZE` or `N_ENVS`
- Disable `USE_AMP` if on older GPU

**Training unstable?**
- Increase `GRAD_CLIP_NORM`
- Reduce `LEARNING_RATE`
- Increase `TRAINING_STARTS`

**Too slow?**
- Enable `USE_AMP`
- Increase `N_ENVS` if you have CPU cores
- Reduce logging frequency

## References

This implementation combines techniques from:
- DQN (Mnih et al., 2015)
- Double DQN (van Hasselt et al., 2016)
- Dueling DQN (Wang et al., 2016)
- Prioritized Experience Replay (Schaul et al., 2016)
- Noisy Networks (Fortunato et al., 2017)
- Rainbow DQN (Hessel et al., 2018)
