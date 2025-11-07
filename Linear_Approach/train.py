import torch
import numpy as np
import random
import tqdm
import csv
from collections import deque

from config import *
from utils.wrapper import make_parallel_env
from agents.sarsa_agent import SARSAAgent
from utils.plotting import plot_training_results, generate_statistics_report


def linear_schedule(start_e, end_e, decay_steps, current_step):
    """Linear decay for epsilon-greedy exploration rate."""
    if current_step < decay_steps:
        return start_e - (start_e - end_e) * (current_step / decay_steps)
    else:
        return end_e


def train_agent():
    envs = make_parallel_env(N_ENVS)
    action_size = envs.single_action_space.n
    agent = SARSAAgent(action_size, LEARNING_RATE)
    
    print(f"\nSARSA Agent initialized. Total Actions: {action_size}")
    print(f"Using {N_ENVS} parallel environments")
    print(f"State representation: RAM ({STATE_SIZE} bytes)")
    print(f"Network architecture: {STATE_SIZE} -> {' -> '.join(map(str, HIDDEN_UNITS))} -> {action_size}")
    
    episodes = 0
    loss = 0.0
    
    scores_window = deque(maxlen=100)
    best_avg_score = -np.inf
    state, info = envs.reset(seed=42)
    episode_rewards = np.zeros(N_ENVS, dtype=np.float32)
    
    # For SARSA, we need to select the first action
    epsilon = EPSILON_START
    current_actions = agent.act(state, epsilon)
    
    # CSV logging
    with open(LOG_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "episode", "epsilon", "avg_reward", "max_reward", "loss"])
    
    last_avg_score, last_max_score, last_episodes = 0.0, 0.0, 0
    last_epsilon, last_loss = 0.0, 0.0
    last_log_step = 0
    
    try:
        with tqdm.tqdm(total=TOTAL_TIMESTEPS, desc="SARSA Training", unit="step") as pbar:
            current_step = 0
            
            while current_step < TOTAL_TIMESTEPS:
                epsilon = linear_schedule(EPSILON_START, EPSILON_END, EPSILON_DECAY_STEPS, current_step)
                
                # Take action (already selected in previous step for SARSA)
                next_state, reward, terminated, truncated, info = envs.step(current_actions)
                
                # Select NEXT action (needed for SARSA update)
                next_actions = agent.act(next_state, epsilon)
                
                dones = terminated | truncated
                episode_rewards += reward
                
                # SARSA learning: Q(s,a) <- Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
                if current_step >= TRAINING_STARTS:
                    loss = agent.learn_batch(state, current_actions, reward, next_state, next_actions, dones)
                
                # Update state and action for next iteration
                state = next_state
                current_actions = next_actions
                
                current_step += N_ENVS
                pbar.update(N_ENVS)
                
                # Handle episode termination
                finished_rewards = []
                for i, done in enumerate(dones):
                    if done:
                        episodes += 1
                        finished_rewards.append(episode_rewards[i])
                        episode_rewards[i] = 0
                
                if finished_rewards:
                    scores_window.extend(finished_rewards)
                    last_avg_score = np.mean(scores_window)
                    last_max_score = np.max(scores_window)
                    last_episodes = episodes
                    last_epsilon = epsilon
                    last_loss = loss
                    
                    # Save best model
                    if last_avg_score > best_avg_score:
                        best_avg_score = last_avg_score
                        save_path = f"{LOG_FOLDER}/{LOG_BEST_MODEL_AS}{int(last_avg_score)}.pth"
                        agent.q_network.save_checkpoint(save_path)
                
                # Update progress bar
                pbar.set_postfix(
                    eps=f"{last_epsilon:.3f}",
                    loss=f"{last_loss:.4f}",
                    avgR=f"{last_avg_score:.1f}",
                    maxR=f"{last_max_score:.0f}",
                    ep=f"{last_episodes}"
                )
                
                # Periodic logging
                if current_step - last_log_step >= LOG_EVERY_N_STEPS:
                    with open(LOG_FILE, mode="a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            current_step,
                            last_episodes,
                            round(last_epsilon, 5),
                            round(last_avg_score, 5),
                            round(last_max_score, 5),
                            round(last_loss, 5)
                        ])
                    last_log_step = current_step
    
    except KeyboardInterrupt:
        tqdm.tqdm.write("\nTraining interrupted by user. Saving final model...")
    
    finally:
        # Save final model
        final_save_path = f'{LOG_FOLDER}/{LOG_FINAL_MODEL_AS}.pth'
        agent.q_network.save_checkpoint(final_save_path)
        tqdm.tqdm.write(f"\nFinal model saved to: {final_save_path}")
        
        # Generate plots and statistics
        tqdm.tqdm.write("\nGenerating training plots and statistics...")
        config_name = f"SARSA_LR{LEARNING_RATE}_G{GAMMA}"
        
        plot_training_results(LOG_FILE, LOG_FOLDER, config_name)
        generate_statistics_report(LOG_FILE, f"{LOG_FOLDER}/statistics_{config_name}.txt")
        
        envs.close()


if __name__ == "__main__":
    # Set random seeds
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    train_agent()
