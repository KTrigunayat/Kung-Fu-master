import numpy as np
from config import FRAME_WIDTH, FRAME_HEIGHT, NUM_FRAMES

class ReplayBuffer:
    """
    Standard uniform replay buffer (for comparison).
    """
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.ptr = 0
        self.size = 0

        self.states = np.empty((buffer_size, NUM_FRAMES, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        self.actions = np.empty(buffer_size, dtype=np.int64)
        self.rewards = np.empty(buffer_size, dtype=np.float32)
        self.next_states = np.empty((buffer_size, NUM_FRAMES, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        self.dones = np.empty(buffer_size, dtype=np.bool_)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def sample(self, batch_size, beta=None):
        """Sample uniformly. Beta parameter ignored for compatibility."""
        indices = np.random.randint(0, self.size, size=batch_size)

        states = self.states[indices].astype(np.float32) / 255.0
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_states = self.next_states[indices].astype(np.float32) / 255.0
        dones = self.dones[indices]

        # Return dummy values for indices and weights for compatibility
        weights = np.ones(batch_size, dtype=np.float32)
        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices, priorities):
        """No-op for uniform buffer."""
        pass

    def __len__(self):
        return self.size
