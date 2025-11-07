import torch
import torch.nn.functional as F
import numpy as np
import random
from models.linear_network import LinearQNetwork
from config import GAMMA, LEARNING_RATE, DEVICE, LAMBDA

class SARSAAgent:
    """
    SARSA agent with linear function approximation.
    On-policy TD learning: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
    """
    def __init__(self, action_size, lr=LEARNING_RATE):
        self.action_size = action_size
        self.gamma = GAMMA
        self.lambda_ = LAMBDA
        
        # Q-network (no target network for SARSA)
        self.q_network = LinearQNetwork(action_size).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        
        # For SARSA, we need to track the current action
        self.last_state = None
        self.last_action = None
        
        print(f"SARSA Agent initialized with {action_size} actions")
        print(f"Network parameters: {sum(p.numel() for p in self.q_network.parameters()):,}")
    
    def act(self, state, epsilon):
        """
        Epsilon-greedy action selection.
        
        Args:
            state: RAM state (128 bytes)
            epsilon: Exploration rate
        
        Returns:
            action: Selected action
        """
        is_single_state = (state.ndim == 1)
        
        if is_single_state:
            state_batch = state[np.newaxis, ...]
        else:
            state_batch = state
        
        # Epsilon-greedy exploration
        if random.random() < epsilon:
            num_actions = state_batch.shape[0]
            random_actions = np.random.randint(self.action_size, size=num_actions)
            return random_actions[0] if is_single_state else random_actions
        
        # Exploitation: select action with highest Q-value
        state_tensor = torch.from_numpy(state_batch).float().to(DEVICE)
        
        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network(state_tensor).cpu().data.numpy()
        self.q_network.train()
        
        best_actions = np.argmax(q_values, axis=1)
        return best_actions[0].item() if is_single_state else best_actions
    
    def learn_step(self, state, action, reward, next_state, next_action, done):
        """
        SARSA learning step: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            next_action: Next action (selected by policy)
            done: Episode termination flag
        
        Returns:
            loss: TD error for logging
        """
        # Convert to tensors
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(DEVICE)
        action_tensor = torch.tensor([action], dtype=torch.long).to(DEVICE)
        reward_tensor = torch.tensor([reward], dtype=torch.float32).to(DEVICE)
        next_state_tensor = torch.from_numpy(next_state).float().unsqueeze(0).to(DEVICE)
        next_action_tensor = torch.tensor([next_action], dtype=torch.long).to(DEVICE)
        done_tensor = torch.tensor([done], dtype=torch.float32).to(DEVICE)
        
        # Current Q-value: Q(s, a)
        q_current = self.q_network(state_tensor).gather(1, action_tensor.unsqueeze(-1))
        
        # Next Q-value: Q(s', a') - using the NEXT ACTION (on-policy)
        with torch.no_grad():
            q_next = self.q_network(next_state_tensor).gather(1, next_action_tensor.unsqueeze(-1))
        
        # SARSA target: r + γQ(s', a')
        q_target = reward_tensor.unsqueeze(-1) + (self.gamma * q_next * (1 - done_tensor.unsqueeze(-1)))
        
        # TD error
        loss = F.mse_loss(q_current, q_target)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    def learn_batch(self, states, actions, rewards, next_states, next_actions, dones):
        """
        Batch SARSA update for parallel environments.
        
        Args:
            states: Batch of states (n_envs, state_size)
            actions: Batch of actions (n_envs,)
            rewards: Batch of rewards (n_envs,)
            next_states: Batch of next states (n_envs, state_size)
            next_actions: Batch of next actions (n_envs,)
            dones: Batch of done flags (n_envs,)
        
        Returns:
            loss: Average TD error
        """
        # Convert to tensors
        states_tensor = torch.from_numpy(states).float().to(DEVICE)
        actions_tensor = torch.from_numpy(actions).long().to(DEVICE)
        rewards_tensor = torch.from_numpy(rewards).float().to(DEVICE)
        next_states_tensor = torch.from_numpy(next_states).float().to(DEVICE)
        next_actions_tensor = torch.from_numpy(next_actions).long().to(DEVICE)
        dones_tensor = torch.from_numpy(dones).float().to(DEVICE)
        
        # Current Q-values: Q(s, a)
        q_current = self.q_network(states_tensor).gather(1, actions_tensor.unsqueeze(-1))
        
        # Next Q-values: Q(s', a') - using NEXT ACTIONS (on-policy)
        with torch.no_grad():
            q_next = self.q_network(next_states_tensor).gather(1, next_actions_tensor.unsqueeze(-1))
        
        # SARSA targets: r + γQ(s', a')
        q_target = rewards_tensor.unsqueeze(-1) + (self.gamma * q_next * (1 - dones_tensor.unsqueeze(-1)))
        
        # TD error
        loss = F.mse_loss(q_current, q_target)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
