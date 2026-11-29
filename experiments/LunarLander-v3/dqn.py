
# Python Libraries
import argparse
import random
from datetime import datetime, timezone

# RL Implementations
from src.agents.dqn_agent import DQNAgent
from src.critics.dqn_critic import DQNCritic
from src.policies.greedy_policy import EpsilonGreedyPolicy
from src.utils.environment import collect_transitions, collect_episodes, discrete_state_encoder, ReplayBuffer
from src.utils.metrics import compute_mean_episode_length, compute_mean_return
from src.utils.lunar_lander import compute_mean_success_rate

# Environment
import gymnasium as gym
import torch
import numpy as np

# Logging Data
from torch.utils.tensorboard import SummaryWriter

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, required=True, help='Random seed used for reproducibility and verifiability of experiments')
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
rng = np.random.default_rng(seed=args.seed)

env_config = {
    'id' : 'LunarLander-v3',
    'continuous' : False,
    'gravity' : -10,
    'enable_wind' : False,
    'wind_power' : 15.0,
    'turbulence_power' : 1.5,
    'render_mode' : 'rgb_array'
}

config = {
    'algorithm' : 'DQN',

    'train_iters' : 10000,
    'transitions_per_train_iter' : 500,
    'discount_factor' : 0.99,
    'batch_size': 256,
    'replay_buffer_size': 100_000,

    'critic_hidden_layer_dim' : 32,
    'critic_num_hidden_layers': 2,
    'critic_updates_per_batch' : 128,
    'exploration_rate' : 0.05,
    'exploration_decay_duration' : 2_000_000,
    'critic_lr' : 1e-3,
    'target_update_freq' : 5,

    'eval_episodes' : 100,
    'eval_frequency' : 500,
    'seed' : args.seed,
    **env_config
}

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
writer = SummaryWriter(f'runs/{env_config['id']}/{config['algorithm']}/seed_{config['seed']}/{run_id}')

train_env = gym.make(**env_config)
act_dim = train_env.action_space.n
obs, info = train_env.reset(seed=config['seed'])
total_env_steps = 0

eval_env = gym.make(**env_config)

if isinstance(train_env.observation_space, gym.spaces.Discrete):
    obs_dim = train_env.observation_space.n
    state_encoder = lambda obs: discrete_state_encoder(obs, obs_dim)
    continuous=False
else:
    continuous=True
    obs_dim = train_env.observation_space.shape[0]
    state_encoder = lambda x : x

critic = DQNCritic(
    obs_dim=obs_dim,
    hidden_layer_dim=config['critic_hidden_layer_dim'],
    act_dim=act_dim,
    num_hidden_layers=config['critic_num_hidden_layers'],
    lr=config['critic_lr'],
    discount_factor=config['discount_factor']
)

behavior_policy = EpsilonGreedyPolicy(critic=critic, epsilon=1.0, action_sampler=train_env.action_space.sample, rng=rng)
target_policy = EpsilonGreedyPolicy(critic=critic, epsilon=0, action_sampler=train_env.action_space.sample, rng=rng)

agent = DQNAgent(
    critic=critic,
    batch_size=config['batch_size'],
    critic_updates_per_batch=config['critic_updates_per_batch'],
    target_update_freq=config['target_update_freq'],
    behavior_policy = behavior_policy,
    target_policy=target_policy,
    replay_buffer=ReplayBuffer(config['replay_buffer_size'], state_encoder=state_encoder, rng=rng, continuous=continuous, obs_dim=obs_dim)
)

for i in range(config['train_iters']):
    print(f'Currently at training iteration {i + 1} / {config['train_iters']}')
    obs, transitions = collect_transitions(train_env, obs, agent.behavior_policy.get_action, num_transitions=config['transitions_per_train_iter'], state_encoder=state_encoder, seed=config['seed'])
    total_env_steps += len(transitions)

    if total_env_steps < config['exploration_decay_duration']:
        agent.behavior_policy.epsilon = max(config['exploration_rate'], 1 - total_env_steps * (1 - config['exploration_rate']) / (config['exploration_decay_duration']))
    writer.add_scalar('train/epsilon', agent.behavior_policy.epsilon, total_env_steps)

    metrics = agent.train(transitions=transitions)

    for (key, value) in metrics.items():
        writer.add_scalar(key, value, total_env_steps)

    if i % config['eval_frequency'] == 0:
        eval_trajectories = collect_episodes(eval_env,
                                            agent.target_policy.get_action, 
                                            config['eval_episodes'], 
                                            state_encoder=state_encoder, 
                                            seed=config['seed'])
        mean_return = compute_mean_return(eval_trajectories)
        mean_episode_length = compute_mean_episode_length(eval_trajectories)
        writer.add_scalar('eval/mean_return', mean_return, total_env_steps)
        writer.add_scalar('eval/mean_episode_length', mean_episode_length, total_env_steps)

save_episodes = rng.choice([i for i in range(config['eval_episodes'])], size = 3, replace=False)
eval_trajectories, recordings = collect_episodes(eval_env, agent.target_policy.get_action, config['eval_episodes'], state_encoder=state_encoder, seed=config['seed'], save_episodes=save_episodes)

# Compute evaluation metrics
mean_return = compute_mean_return(eval_trajectories)
mean_episode_length = compute_mean_episode_length(eval_trajectories)
mean_success_rate = compute_mean_success_rate(eval_trajectories)

# Record Videos
videos = [torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0) for video in recordings]
for i, video in enumerate(videos): 
    writer.add_video(
        f"evaluation/video_{i}",
        video,
        global_step=total_env_steps,
        fps=4
    )

writer.add_hparams(
    hparam_dict=config,
    metric_dict={
        'eval/mean_return': mean_return,
        'eval/mean_episode_length' : mean_episode_length,
        'eval/mean_success_rate': mean_success_rate
    },

)

writer.close()
train_env.close()
eval_env.close()
    