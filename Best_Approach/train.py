import torch
import numpy as np
import random
import time
import tqdm
import csv
from collections import deque
from torch.utils.tensorboard import SummaryWriter

from config import *
from utils.wrapper import make_parallel_env 
from agents.dqn_agent import DQNAgent
from utils.plotting import plot_training_results, generate_statistics_report


def linear_schedule(start_e, end_e, decay_steps, current_step):
    """Linear decay for epsilon-greedy exploration rate."""
    if current_step < decay_steps:
        return start_e - (start_e - end_e) * (current_step / decay_steps)
    else:
        return end_e


def save_checkpoint(agent, optimizer, step, episode, best_score, path):
    """Save complete training checkpoint for resuming."""
    checkpoint = {
        'step': step,
        'episode': episode,
        'best_score': best_score,
        'q_network_state': agent.q_network.state_dict(),
        'target_network_state': agent.target_network.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'frame_count': agent.frame_count,
    }
    torch.save(checkpoint, path)


def load_checkpoint(agent, optimizer, path):
    """Load checkpoint and resume training."""
    checkpoint = torch.load(path, map_location=DEVICE)
    agent.q_network.load_state_dict(checkpoint['q_network_state'])
    agent.target_network.load_state_dict(checkpoint['target_network_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    agent.frame_count = checkpoint['frame_count']
    return checkpoint['step'], checkpoint['episode'], checkpoint['best_score']


def train_agent(resume_from=None):
    # Initialize TensorBoard
    writer = SummaryWriter(log_dir=f"{LOG_FOLDER}/tensorboard")
    
    envs = make_parallel_env(N_ENVS)
    action_size = envs.single_action_space.n 
    agent = DQNAgent(action_size, BUFFER_SIZE, LEARNING_RATE)
    
    # Learning rate scheduler
    scheduler = None
    if USE_LR_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            agent.optimizer, mode='max', factor=LR_SCHEDULER_FACTOR, 
            patience=LR_SCHEDULER_PATIENCE, verbose=True
        )
    
    print(f"Agent initialized. Total Actions: {action_size}")
    print(f"Using {N_ENVS} parallel environments for faster data collection.")
    print(f"Algorithm Configuration:")
    print(f"  - Double DQN: {USE_DOUBLE_DQN}")
    print(f"  - Dueling Network: {USE_DUELING_DQN}")
    print(f"  - Noisy Networks: {USE_NOISY_NETS}")
    print(f"  - Prioritized Replay: {USE_PER}")
    print(f"  - N-Step Returns: {N_STEP}")
    print(f"  - Mixed Precision: {USE_AMP}")
    
    # Initialize training variables
    start_step = 0
    episodes = 0
    best_avg_score = -np.inf
    loss = 0.0

    # Resume from checkpoint if provided
    if resume_from:
        print(f"Resuming from checkpoint: {resume_from}")
        start_step, episodes, best_avg_score = load_checkpoint(agent, agent.optimizer, resume_from)
        print(f"Resumed at step {start_step}, episode {episodes}, best score {best_avg_score:.2f}")

    scores_window = deque(maxlen=100)
    state, info = envs.reset(seed=42)
    episode_rewards = np.zeros(N_ENVS, dtype=np.float32)

    # CSV logging
    csv_exists = resume_from is not None
    with open(LOG_FILE, mode="a" if csv_exists else "w", newline="") as f:
        writer_csv = csv.writer(f)
        if not csv_exists:
            writer_csv.writerow(["step", "episode", "epsilon", "avg_reward", "max_reward", "loss", "lr"])

    last_avg_score, last_max_score, last_episodes = 0.0, 0.0, episodes
    last_epsilon, last_loss = 0.0, 0.0
    last_log_step = start_step

    try:
        with tqdm.tqdm(total=TOTAL_TIMESTEPS, initial=start_step, desc="Training Progress", unit="step") as pbar:
            current_step = start_step
            
            while current_step < TOTAL_TIMESTEPS:
                # Epsilon for epsilon-greedy (ignored if using noisy networks)
                epsilon = 0.0 if USE_NOISY_NETS else linear_schedule(
                    EPSILON_START, EPSILON_END, EPSILON_DECAY_STEPS, current_step
                )

                actions = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, info = envs.step(actions)

                dones = terminated | truncated
                episode_rewards += reward

                # Store transitions
                for i in range(N_ENVS):
                    agent.save_step(state[i], actions[i], reward[i], next_state[i], dones[i])
                
                state = next_state
                current_step += N_ENVS
                pbar.update(N_ENVS)
                
                # Learning step
                if current_step >= TRAINING_STARTS:
                    loss = agent.learn()
                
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

                    # TensorBoard logging
                    writer.add_scalar('Reward/Episode', np.mean(finished_rewards), episodes)
                    writer.add_scalar('Reward/Average_100', last_avg_score, episodes)
                    
                    # Save best model
                    if last_avg_score > best_avg_score:
                        best_avg_score = last_avg_score
                        save_path = f"{LOG_FOLDER}/{LOG_CURRENT_BEST_MODEL_AS}{int(last_avg_score)}.pth"
                        agent.q_network.save_checkpoint(save_path)
                        
                        # Save full checkpoint
                        checkpoint_path = f"{CHECKPOINT_FOLDER}/best_checkpoint.pth"
                        save_checkpoint(agent, agent.optimizer, current_step, episodes, best_avg_score, checkpoint_path)
                        
                        # Update LR scheduler
                        if scheduler:
                            scheduler.step(last_avg_score)

                # Update progress bar
                current_lr = agent.optimizer.param_groups[0]['lr']
                pbar.set_postfix(
                    eps=f"{last_epsilon:.3f}",
                    loss=f"{last_loss:.4f}",
                    avgR=f"{last_avg_score:.1f}",
                    maxR=f"{last_max_score:.0f}",
                    ep=f"{last_episodes}",
                    lr=f"{current_lr:.2e}"
                )

                # Periodic logging
                if current_step - last_log_step >= LOG_EVERY_N_STEPS:
                    with open(LOG_FILE, mode="a", newline="") as f:
                        writer_csv = csv.writer(f)
                        writer_csv.writerow([
                            current_step,
                            last_episodes,
                            round(last_epsilon, 5),
                            round(last_avg_score, 5),
                            round(last_max_score, 5),
                            round(last_loss, 5),
                            f"{current_lr:.2e}"
                        ])
                    
                    # TensorBoard logging
                    writer.add_scalar('Training/Loss', last_loss, current_step)
                    writer.add_scalar('Training/Epsilon', last_epsilon, current_step)
                    writer.add_scalar('Training/Learning_Rate', current_lr, current_step)
                    
                    last_log_step = current_step

                # Periodic checkpoint
                if current_step % 100000 == 0:
                    checkpoint_path = f"{CHECKPOINT_FOLDER}/checkpoint_step_{current_step}.pth"
                    save_checkpoint(agent, agent.optimizer, current_step, episodes, best_avg_score, checkpoint_path)

    except KeyboardInterrupt:
        tqdm.tqdm.write("\nTraining interrupted by user. Saving final model...")
        
    finally:
        # Save final model
        final_save_path = f'{LOG_FOLDER}/{LOG_FINAL_BEST_MODEL_AS}.pth'
        agent.q_network.save_checkpoint(final_save_path)
        
        # Save final checkpoint
        final_checkpoint_path = f"{CHECKPOINT_FOLDER}/final_checkpoint.pth"
        save_checkpoint(agent, agent.optimizer, current_step, episodes, best_avg_score, final_checkpoint_path)
        
        tqdm.tqdm.write(f"\nFinal model saved to: {final_save_path}")
        tqdm.tqdm.write(f"Final checkpoint saved to: {final_checkpoint_path}")
        
        # Generate plots and statistics
        tqdm.tqdm.write("\nGenerating training plots and statistics...")
        config_name = f"LR{LEARNING_RATE}_BS{BATCH_SIZE}_G{GAMMA}"
        if USE_DOUBLE_DQN:
            config_name += "_DDQN"
        if USE_DUELING_DQN:
            config_name += "_Dueling"
        if USE_NOISY_NETS:
            config_name += "_Noisy"
        if USE_PER:
            config_name += "_PER"
        config_name += f"_N{N_STEP}"
        
        plot_training_results(LOG_FILE, LOG_FOLDER, config_name)
        generate_statistics_report(LOG_FILE, f"{LOG_FOLDER}/statistics_{config_name}.txt")
        
        writer.close()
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
    
    # To resume training, uncomment and provide checkpoint path:
    # train_agent(resume_from="results_best/checkpoints/checkpoint_step_1000000.pth")
    
    train_agent()
