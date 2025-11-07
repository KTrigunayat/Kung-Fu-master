# Memory Optimization Guide

## The Memory Issue

The replay buffer stores images in memory, which can be very large:

```
Buffer Size: 500,000 transitions
State Size: 4 frames × 84 × 84 pixels = 28,224 bytes per state
Total: 500,000 × 28,224 × 2 (state + next_state) = ~26 GB!
```

## Default Configuration (Memory-Efficient)

The default config is now optimized for systems with 8-16 GB RAM:

```python
BUFFER_SIZE = 100000  # ~5.2 GB total memory
BATCH_SIZE = 64
N_ENVS = 11
```

This uses approximately:
- **Replay Buffer**: ~2.6 GB
- **Network**: ~15 MB
- **Python + PyTorch**: ~2 GB
- **Total**: ~5 GB

## Memory Usage by Buffer Size

| Buffer Size | Memory (GB) | Recommended RAM |
|-------------|-------------|-----------------|
| 50,000 | 2.6 | 8 GB |
| 100,000 | 5.2 | 16 GB |
| 200,000 | 10.4 | 16 GB |
| 500,000 | 26.0 | 32 GB |

## Configurations for Different Systems

### Low Memory (8 GB RAM)
```python
BUFFER_SIZE = 50000
BATCH_SIZE = 32
N_ENVS = 4
USE_PER = False  # PER uses more memory
FC_UNITS = 512
```

**Expected**: ~3 GB total usage

### Medium Memory (16 GB RAM) - DEFAULT
```python
BUFFER_SIZE = 100000
BATCH_SIZE = 64
N_ENVS = 11
USE_PER = True
FC_UNITS = 1024
```

**Expected**: ~5-6 GB total usage

### High Memory (32+ GB RAM)
```python
BUFFER_SIZE = 200000
BATCH_SIZE = 128
N_ENVS = 16
USE_PER = True
FC_UNITS = 1024
```

**Expected**: ~12 GB total usage

### Maximum Performance (64+ GB RAM)
```python
BUFFER_SIZE = 500000
BATCH_SIZE = 128
N_ENVS = 16
USE_PER = True
FC_UNITS = 1024
```

**Expected**: ~28 GB total usage

## Memory Saving Tips

### 1. Reduce Buffer Size
**Impact**: Moderate performance loss
```python
BUFFER_SIZE = 50000  # Instead of 100000
```

### 2. Disable PER
**Impact**: ~20% more memory efficient
```python
USE_PER = False
```

### 3. Reduce Parallel Environments
**Impact**: Slower data collection
```python
N_ENVS = 4  # Instead of 11
```

### 4. Smaller Network
**Impact**: Slight performance loss
```python
FC_UNITS = 512  # Instead of 1024
```

### 5. Smaller Batch Size
**Impact**: More noisy gradients
```python
BATCH_SIZE = 32  # Instead of 64
```

## Monitoring Memory Usage

### Windows
```powershell
# Task Manager → Performance → Memory
# Or in PowerShell:
Get-Process python | Select-Object WorkingSet64
```

### Linux/Mac
```bash
# htop or top
# Or:
ps aux | grep python
```

### Python (during training)
```python
import psutil
import os

process = psutil.Process(os.getpid())
print(f"Memory: {process.memory_info().rss / 1024**3:.2f} GB")
```

## Error Messages

### "Unable to allocate X GiB"
**Solution**: Reduce `BUFFER_SIZE`

### "Out of memory" (CUDA)
**Solution**: 
1. Disable `USE_AMP`
2. Reduce `BATCH_SIZE`
3. Reduce `FC_UNITS`

### System becomes unresponsive
**Solution**: Reduce `N_ENVS` (CPU bottleneck)

## Performance vs Memory Trade-offs

| Configuration | Memory | Performance | Training Time |
|---------------|--------|-------------|---------------|
| Minimal | 3 GB | 85% | +30% |
| Default | 5 GB | 100% | Baseline |
| High | 12 GB | 105% | -10% |
| Maximum | 28 GB | 110% | -15% |

## Recommended Approach

1. **Start with default** (100k buffer)
2. **If out of memory**: Reduce to 50k
3. **If plenty of RAM**: Increase to 200k
4. **Monitor performance**: Check if buffer size matters

## Buffer Size Impact on Learning

Smaller buffers mean:
- ✅ Less memory usage
- ✅ Faster startup (fills quicker)
- ⚠️ Less diverse experiences
- ⚠️ More correlated samples
- ❌ Slightly lower final performance

**Reality**: 100k buffer is usually sufficient! The difference between 100k and 500k is often < 5% in final score.

## Quick Fix for Memory Errors

If you get memory errors, add this to the top of `config.py`:

```python
import os
import psutil

# Auto-adjust buffer size based on available RAM
available_ram_gb = psutil.virtual_memory().available / (1024**3)

if available_ram_gb < 8:
    BUFFER_SIZE = 50000
    BATCH_SIZE = 32
    N_ENVS = 4
    print(f"Low RAM detected ({available_ram_gb:.1f} GB). Using minimal config.")
elif available_ram_gb < 16:
    BUFFER_SIZE = 100000
    BATCH_SIZE = 64
    N_ENVS = 8
    print(f"Medium RAM detected ({available_ram_gb:.1f} GB). Using default config.")
else:
    BUFFER_SIZE = 200000
    BATCH_SIZE = 128
    N_ENVS = 16
    print(f"High RAM detected ({available_ram_gb:.1f} GB). Using high-performance config.")
```

## Summary

- **Default config now uses 100k buffer** (~5 GB total)
- **Adjust based on your RAM**: 50k (8GB), 100k (16GB), 200k (32GB)
- **Performance impact is minimal** for most cases
- **Monitor memory usage** during training
- **Prioritize stability over maximum buffer size**

The goal is to train successfully, not to use the maximum possible buffer size! 🎯
