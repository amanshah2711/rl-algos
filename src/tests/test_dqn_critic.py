from src.agents.dqn_agent import DQNAgent
from src.critics.dqn_critic import DQNCritic
from src.policies.greedy_policy import EpsilonGreedyPolicy
from src.utils.visualization import plot_state_action_value
from src.utils.environment import collect_transitions, collect_episodes, discrete_state_encoder, ReplayBuffer
from src.utils.metrics import compute_mean_return, compute_mean_episode_length
# Environment
import probe_envs.env1
import gymnasium as gym
import torch
import numpy as np


def test_env1():
    # env1 has only 1 action, 1 observation, terminates in 1 timestep with reward 1
    critic = DQNCritic(
        obs_dim=1,
        hidden_layer_dim=8,
        act_dim=1,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.95
    )

    batch_size = 64 

    obses = np.zeros((batch_size, 1))
    acts = np.zeros((batch_size, ))
    rewards = np.ones((batch_size,))
    next_obses = np.zeros((batch_size, 1))
    terminals = np.ones((batch_size))

    for _ in range(1000):
        critic.update(obses, acts, rewards, next_obses, terminals)

    q00 = critic.get_state_action_value(np.zeros((1,1)))
    np.testing.assert_allclose(q00.squeeze(), 1.0, atol=5e-4)

def test_env2():

    critic = DQNCritic(
        obs_dim=1,
        hidden_layer_dim=8,
        act_dim=2,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.95
    )

    batch_size = 64
    obses = np.zeros((batch_size, 1))
    acts = np.zeros((batch_size, ))
    acts[33:] = 1
    rewards = np.ones((batch_size,))
    rewards[33:] = -1
    next_obses = np.zeros((batch_size, 1))
    terminals = np.ones((batch_size))

    for _ in range(1000):
        critic.update(obses, acts, rewards, next_obses, terminals)

    q00, q01 = critic.get_state_action_value(np.zeros((1,1))).squeeze()
    np.testing.assert_allclose(q00, 1.0, atol=5e-4)
    np.testing.assert_allclose(q01, -1.0, atol=5e-4)
    print(critic.get_state_action_value(np.zeros((1,1))))

def test_env3():
    critic = DQNCritic(
        obs_dim=1,
        hidden_layer_dim=8,
        act_dim=1,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.5
    )

    batch_size = 64
    obses = np.zeros((batch_size, 1))
    obses[33:] = 1
    acts = np.zeros((batch_size, ))
    rewards = np.zeros((batch_size,))
    rewards[33:] = 1
    next_obses = np.ones((batch_size, 1))
    next_obses[33:] = 2
    terminals = np.zeros((batch_size))
    terminals[33:] = 1

    for _ in range(20):
        for _ in range(1000):
            critic.update(obses, acts, rewards, next_obses, terminals)
        critic.update_target_network()

    q00, q10 = critic.get_state_action_value(np.array([[0],[1]])).squeeze()
    np.testing.assert_allclose(q00, 0.5, atol=5e-4)
    np.testing.assert_allclose(q10, 1.0, atol=5e-4)
    print('env3', critic.get_state_action_value(np.zeros((1, 1))))
    print('env3', critic.get_state_action_value(np.ones((1, 1))))
    print('env3', critic.get_state_action_value(np.array(2.0).reshape((1,1))))