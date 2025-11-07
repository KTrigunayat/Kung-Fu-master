import torch
import torch.nn as nn
import torch.nn.functional as F
from config import STATE_SIZE, HIDDEN_UNITS

class LinearQNetwork(nn.Module):
    """
    Simple linear function approximation network for SARSA.
    Takes RAM state (128 bytes) as input.
    """
    def __init__(self, action_size):
        super(LinearQNetwork, self).__init__()
        
        self.action_size = action_size
        
        # Build network layers
        layers = []
        input_size = STATE_SIZE
        
        for hidden_size in HIDDEN_UNITS:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(input_size, action_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        """
        Forward pass.
        
        Args:
            state: RAM state (batch_size, 128)
        
        Returns:
            Q-values for each action (batch_size, action_size)
        """
        # Normalize RAM values to [0, 1]
        if state.dtype == torch.uint8:
            state = state.float() / 255.0
        
        return self.network(state)
    
    def save_checkpoint(self, path):
        """Save model weights."""
        torch.save(self.state_dict(), path)
    
    def load_checkpoint(self, path, device):
        """Load model weights."""
        self.load_state_dict(torch.load(path, map_location=device))
