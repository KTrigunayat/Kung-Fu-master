import torch
import torch.nn.functional as F
import numpy as np
import random
from models.q_network import QNetwork
from memory.prioritized_replay_buffer import PrioritizedReplayBuffer
from memory.replay_buffer import ReplayBuffer
from config import (GAMMA, BATCH_SIZE, LEARNING_RATE, DEVICE, TARGET_UPDATE_FREQ, 
                    TAU, USE_DOUBLE_DQN, USE_PER, PER_BETA_START, PER_BETA_FRAMES,
                    GRAD_CLIP_NORM, N_STEP, USE_AMP, USE_NOISY_NETS)

class DQNAgent:
    def __init__(self, action_size, buffer_size, lr):
        self.action_size = action_size
        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE
        self.update_count = 0
        self.use_double_dqn = USE_DOUBLE_DQN
        self.use_per = USE_PER
        self.use_noisy = USE_NOISY_NETS
        self.n_step = N_STEP
        
        # Beta annealing for PER
        self.beta_start = PER_BETA_START
        self.beta_frames = PER_BETA_FRAMES
        self.frame_count = 0

        # Networks
        self.q_network = QNetwork(action_size).to(DEVICE)
        self.target_network = QNetwork(action_size).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr, eps=1.5e-4)
        
        # Mixed precision training
        self.use_amp = USE_AMP and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # Memory
        if self.use_per:
            self.memory = PrioritizedReplayBuffer(buffer_size)
        else:
            self.memory = ReplayBuffer(buffer_size)

        # N-step buffer for each parallel environment
        self.n_step_buffers = []

    def act(self, state, epsilon=0.0):
        """
        Action selection with epsilon-greedy or noisy networks.
        """
        is_single_state = (state.ndim == 3)
        
        if is_single_state:
            state_batch = state[np.newaxis, ...]
        else:
            state_batch = state
        
        # Epsilon-greedy (only if not using noisy networks)
        if not self.use_noisy and random.random() < epsilon:
            num_actions = state_batch.shape[0]
            random_actions = np.random.randint(self.action_size, size=num_actions)
            return random_actions[0] if is_single_state else random_actions
        
        # Network prediction
        state_tensor = torch.from_numpy(state_batch).float().to(DEVICE)
        
        self.q_network.eval()
        with torch.no_grad():
            if self.use_noisy:
                self.q_network.reset_noise()
            q_values = self.q_network(state_tensor).cpu().data.numpy()
        self.q_network.train()
        
        best_actions = np.argmax(q_values, axis=1)
        return best_actions[0].item() if is_single_state else best_actions

    def save_step(self, state, action, reward, next_state, done):
        """Save transition with reward clipping."""
        # Clip rewards to [-1, 1] for stability
        clipped_reward = np.clip(reward, -1.0, 1.0)
        self.memory.add(state, action, clipped_reward, next_state, done)

    def learn(self):
        """
        Optimized learning with Double DQN, PER, and gradient clipping.
        """
        if len(self.memory) < self.batch_size:
            return 0.0

        self.frame_count += 1
        
        # Anneal beta for PER
        beta = min(1.0, self.beta_start + self.frame_count * (1.0 - self.beta_start) / self.beta_frames)
        
        # Sample from memory
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(self.batch_size, beta)

        states = torch.from_numpy(states).float().to(DEVICE)
        actions = torch.from_numpy(actions).long().to(DEVICE)
        rewards = torch.from_numpy(rewards).float().to(DEVICE)
        next_states = torch.from_numpy(next_states).float().to(DEVICE)
        dones = torch.from_numpy(dones).float().to(DEVICE)
        weights = torch.from_numpy(weights).float().to(DEVICE)

        # Mixed precision training
        if self.use_amp:
            with torch.cuda.amp.autocast():
                loss, td_errors = self._compute_loss(states, actions, rewards, next_states, dones, weights)
            
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), GRAD_CLIP_NORM)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss, td_errors = self._compute_loss(states, actions, rewards, next_states, dones, weights)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), GRAD_CLIP_NORM)
            self.optimizer.step()

        # Update priorities in PER
        if self.use_per:
            priorities = td_errors.detach().cpu().numpy()
            self.memory.update_priorities(indices, priorities)

        # Soft target network update
        self.update_count += 1
        if TARGET_UPDATE_FREQ == 1:
            self._soft_update_target_network()
        elif self.update_count % TARGET_UPDATE_FREQ == 0:
            self.update_target_network()

        return loss.item()

    def _compute_loss(self, states, actions, rewards, next_states, dones, weights):
        """Compute loss with Double DQN."""
        # Current Q values
        q_currents = self.q_network(states).gather(1, actions.unsqueeze(-1))

        with torch.no_grad():
            if self.use_noisy:
                self.target_network.reset_noise()
                
            if self.use_double_dqn:
                # Double DQN: use online network to select actions
                if self.use_noisy:
                    self.q_network.reset_noise()
                best_actions = self.q_network(next_states).argmax(1, keepdim=True)
                q_targets_next = self.target_network(next_states).gather(1, best_actions)
            else:
                # Standard DQN
                q_targets_next = self.target_network(next_states).max(1)[0].unsqueeze(-1)
        
        # N-step TD target
        gamma_n = self.gamma ** self.n_step
        q_targets = rewards.unsqueeze(-1) + (gamma_n * q_targets_next * (1 - dones.unsqueeze(-1)))

        # TD errors for PER
        td_errors = torch.abs(q_currents - q_targets).squeeze()

        # Weighted MSE loss
        loss = (weights.unsqueeze(-1) * F.mse_loss(q_currents, q_targets, reduction='none')).mean()

        return loss, td_errors

    def _soft_update_target_network(self):
        """Soft update using Polyak averaging."""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)

    def update_target_network(self):
        """Hard update (copy weights)."""
        self.target_network.load_state_dict(self.q_network.state_dict())
