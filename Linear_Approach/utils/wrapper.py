import gymnasium as gym
import ale_py
import numpy as np
from config import RENDER_MODE_HUMAN, RENDER_MODE_AGENT, N_ENVS, ENV_ID

def make_env_human(env_id):
    """Create environment for human play."""
    return gym.make(env_id, render_mode=RENDER_MODE_HUMAN, obs_type="ram")

def _make_training_env(env_id):
    """
    Create training environment using RAM observations.
    RAM state is 128 bytes representing game state.
    """
    env = gym.make(env_id, render_mode=RENDER_MODE_AGENT, obs_type="ram")
    return env

def _make_single_env():
    """Create a single training environment."""
    return _make_training_env(ENV_ID)

def make_parallel_env(n_envs=N_ENVS):
    """Create parallel environments for faster training."""
    return gym.vector.AsyncVectorEnv([lambda: _make_single_env() for _ in range(n_envs)])

