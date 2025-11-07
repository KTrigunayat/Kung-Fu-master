import numpy as np
from config import FRAME_WIDTH, FRAME_HEIGHT, NUM_FRAMES, PER_ALPHA, PER_EPSILON

class SumTree:
    """
    Sum Tree data structure for efficient prioritized sampling.
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)

        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer using Sum Tree.
    """
    def __init__(self, buffer_size, alpha=PER_ALPHA):
        self.tree = SumTree(buffer_size)
        self.buffer_size = buffer_size
        self.alpha = alpha
        self.max_priority = 1.0

        # Pre-allocate arrays for efficiency
        self.states = np.empty((buffer_size, NUM_FRAMES, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        self.actions = np.empty(buffer_size, dtype=np.int64)
        self.rewards = np.empty(buffer_size, dtype=np.float32)
        self.next_states = np.empty((buffer_size, NUM_FRAMES, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        self.dones = np.empty(buffer_size, dtype=np.bool_)

    def add(self, state, action, reward, next_state, done):
        """Add experience with maximum priority."""
        idx = self.tree.write
        
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done

        priority = self.max_priority ** self.alpha
        self.tree.add(priority, idx)

    def sample(self, batch_size, beta):
        """Sample a batch with priorities."""
        batch_indices = []
        batch_priorities = []
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)
            idx, priority, data_idx = self.tree.get(s)
            batch_indices.append(idx)
            batch_priorities.append(priority)

        # Get actual data
        data_indices = [idx - self.tree.capacity + 1 for idx in batch_indices]
        
        states = self.states[data_indices].astype(np.float32) / 255.0
        actions = self.actions[data_indices]
        rewards = self.rewards[data_indices]
        next_states = self.next_states[data_indices].astype(np.float32) / 255.0
        dones = self.dones[data_indices]

        # Calculate importance sampling weights
        sampling_probabilities = np.array(batch_priorities) / self.tree.total()
        weights = (self.tree.n_entries * sampling_probabilities) ** (-beta)
        weights /= weights.max()  # Normalize

        return states, actions, rewards, next_states, dones, batch_indices, weights

    def update_priorities(self, indices, priorities):
        """Update priorities for sampled transitions."""
        for idx, priority in zip(indices, priorities):
            priority = (priority + PER_EPSILON) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return self.tree.n_entries
