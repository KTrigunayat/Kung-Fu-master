import torch
import torch.nn as nn
import torch.nn.functional as F
from config import NUM_FRAMES, CONV_OUT_CHANNELS, CONV_KERNELS, CONV_STRIDES, FC_UNITS, CONV_OUT_SIZE, USE_DUELING_DQN, USE_NOISY_NETS
from models.noisy_linear import NoisyLinear

class QNetwork(nn.Module):
    def __init__(self, action_size):
        """
        Improved Q-Network with Dueling Architecture and Noisy Networks.
        """
        super(QNetwork, self).__init__()
        self.action_size = action_size
        self.use_dueling = USE_DUELING_DQN
        self.use_noisy = USE_NOISY_NETS

        # Convolutional layers with Batch Normalization
        self.conv1 = nn.Conv2d(NUM_FRAMES, CONV_OUT_CHANNELS[0], CONV_KERNELS[0], CONV_STRIDES[0])
        self.bn1 = nn.BatchNorm2d(CONV_OUT_CHANNELS[0])
        
        self.conv2 = nn.Conv2d(CONV_OUT_CHANNELS[0], CONV_OUT_CHANNELS[1], CONV_KERNELS[1], CONV_STRIDES[1])
        self.bn2 = nn.BatchNorm2d(CONV_OUT_CHANNELS[1])
        
        self.conv3 = nn.Conv2d(CONV_OUT_CHANNELS[1], CONV_OUT_CHANNELS[2], CONV_KERNELS[2], CONV_STRIDES[2])
        self.bn3 = nn.BatchNorm2d(CONV_OUT_CHANNELS[2])

        # Choose linear layer type
        LinearLayer = NoisyLinear if self.use_noisy else nn.Linear

        if self.use_dueling:
            # Dueling DQN: Separate value and advantage streams
            self.value_fc1 = LinearLayer(CONV_OUT_SIZE, FC_UNITS)
            self.value_fc2 = LinearLayer(FC_UNITS, 1)
            
            self.advantage_fc1 = LinearLayer(CONV_OUT_SIZE, FC_UNITS)
            self.advantage_fc2 = LinearLayer(FC_UNITS, action_size)
        else:
            # Standard DQN
            self.fc1 = LinearLayer(CONV_OUT_SIZE, FC_UNITS)
            self.fc2 = LinearLayer(FC_UNITS, action_size)

    def forward(self, x):
        """Forward pass through the network."""
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        x = x.view(x.size(0), -1)

        if self.use_dueling:
            # Value stream
            value = F.relu(self.value_fc1(x))
            value = self.value_fc2(value)
            
            # Advantage stream
            advantage = F.relu(self.advantage_fc1(x))
            advantage = self.advantage_fc2(advantage)
            
            # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
            q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
            return q_values
        else:
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    def reset_noise(self):
        """Reset noise for all noisy layers."""
        if self.use_noisy:
            if self.use_dueling:
                self.value_fc1.reset_noise()
                self.value_fc2.reset_noise()
                self.advantage_fc1.reset_noise()
                self.advantage_fc2.reset_noise()
            else:
                self.fc1.reset_noise()
                self.fc2.reset_noise()

    def save_checkpoint(self, path):
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path, device):
        self.load_state_dict(torch.load(path, map_location=device))
