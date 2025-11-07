import torch
import numpy as np
from utils.wrapper import make_env_human
from models.linear_network import LinearQNetwork
from config import ENV_ID, DEVICE
import time

def evaluate_agent(model_path, num_episodes=5, render=True):
    """
    Evaluate a trained SARSA agent.
    
    Args:
        model_path: Path to saved model weights
        num_episodes: Number of episodes to run
        render: Whether to render the game
    """
    env = make_env_human(ENV_ID) if render else make_env_human(ENV_ID)
    action_size = env.action_space.n
    
    # Load model
    agent = LinearQNetwork(action_size).to(DEVICE)
    agent.load_checkpoint(model_path, DEVICE)
    agent.eval()
    
    print(f"Loaded SARSA model from: {model_path}")
    print(f"Evaluating for {num_episodes} episodes...")
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        while not done:
            # Prepare state (RAM is already 1D)
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(DEVICE)
            
            # Get action from network (greedy)
            with torch.no_grad():
                q_values = agent(state_tensor)
                action = q_values.argmax(1).item()
            
            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            steps += 1
            
            if render:
                env.render()
                time.sleep(0.01)
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{num_episodes} - Reward: {episode_reward:.2f}, Steps: {steps}")
    
    env.close()
    
    # Print statistics
    print("\n" + "="*50)
    print(f"Evaluation Results ({num_episodes} episodes):")
    print(f"  Mean Reward: {np.mean(episode_rewards):.2f}")
    print(f"  Std Reward: {np.std(episode_rewards):.2f}")
    print(f"  Min Reward: {np.min(episode_rewards):.2f}")
    print(f"  Max Reward: {np.max(episode_rewards):.2f}")
    print("="*50)
    
    return episode_rewards


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py <model_path> [num_episodes]")
        print("Example: python evaluate.py results_linear/kungfu_sarsa_final.pth 10")
        sys.exit(1)
    
    model_path = sys.argv[1]
    num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    evaluate_agent(model_path, num_episodes=num_episodes, render=True)
