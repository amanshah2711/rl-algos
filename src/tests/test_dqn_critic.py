from src.critics.dqn_critic import DQNCritic
import numpy as np

def test_env1():
    # env1 has only 1 action, 1 observation, terminates in 1 timestep with reward 1
    critic = DQNCritic(
        obs_dim=1,
        hidden_layer_dim=8,
        act_dim=1,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.95,
        discrete=True
    )

    batch_size = 64 

    obses = np.zeros((batch_size, ), dtype=np.int32)
    acts = np.zeros((batch_size, ), dtype=np.int32)
    rewards = np.ones((batch_size,))
    next_obses = np.zeros((batch_size, ), dtype=np.int32)
    terminals = np.ones((batch_size))

    for _ in range(1000):
        critic.update(obses, acts, rewards, next_obses, terminals)

    q00 = critic.get_state_action_value(np.zeros((1,1), dtype=np.int32))
    np.testing.assert_allclose(q00.squeeze(), 1.0, atol=5e-4)

def test_env2():
    critic = DQNCritic(
        obs_dim=2,
        hidden_layer_dim=8,
        act_dim=1,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.5,
        discrete=True
    ) 

    batch_size = 256

    obses = np.zeros((batch_size, ), dtype=np.int32)
    obses[batch_size // 2 + 1:] = 1

    acts = np.zeros((batch_size,), dtype=np.int32)

    rewards = np.zeros((batch_size, ))
    rewards[batch_size // 2 + 1:] = 1.0

    next_obses = np.zeros((batch_size, ), dtype=np.int32)
    next_obses[batch_size//2+1:] = 0

    terminals = np.ones((batch_size, ))

    for _ in range(10):
        for _ in range(1000):
            critic.update(obses, acts, rewards, next_obses, terminals)
        critic.update_target_network

    q00, q10 = critic.get_state_action_value(np.array([0, 1])).squeeze()
    np.testing.assert_allclose(q00, 0.0, atol=5e-4)
    np.testing.assert_allclose(q10, 1.0, atol=5e-4)
    print('env2', q00)
    print('env2', q10)


def test_env3():
    critic = DQNCritic(
        obs_dim=2,
        hidden_layer_dim=8,
        act_dim=1,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.5,
        discrete=True
    )

    batch_size = 256

    obses = np.zeros((batch_size, ), dtype=np.int32)
    obses[33:] = 1

    acts = np.zeros((batch_size, ), dtype=np.int32)
    rewards = np.zeros((batch_size,))
    rewards[33:] = 1

    next_obses = np.ones((batch_size, ), dtype=np.int32)
    next_obses[33:] = 0

    terminals = np.zeros((batch_size,))
    terminals[33:] = 1

    for _ in range(10):
        for _ in range(1000):
            critic.update(obses, acts, rewards, next_obses, terminals)
        critic.update_target_network()

    q00, q10 = critic.get_state_action_value(np.array([0, 1])).squeeze()
    np.testing.assert_allclose(q00, 0.5, atol=5e-4)
    np.testing.assert_allclose(q10, 1.0, atol=5e-4)
    print('env3', q00)
    print('env3', q10)


def test_env4():

    critic = DQNCritic(
        obs_dim=1,
        hidden_layer_dim=8,
        act_dim=2,
        num_hidden_layers=1,
        lr=1e-3,
        discount_factor=0.95,
        discrete=True
    )

    batch_size = 256
    obses = np.zeros((batch_size, ), dtype=np.int32)
    acts = np.zeros((batch_size, ), dtype=np.int32)
    acts[batch_size//2+1:] = 1
    rewards = np.ones((batch_size,))
    rewards[batch_size//2+1:] = -1
    next_obses = np.zeros((batch_size, ), dtype=np.int32)
    terminals = np.ones((batch_size))

    for _ in range(10):
        for _ in range(1000):
            critic.update(obses, acts, rewards, next_obses, terminals)

    q00, q01 = critic.get_state_action_value(0).squeeze()
    np.testing.assert_allclose(q00, 1.0, atol=5e-4)
    np.testing.assert_allclose(q01, -1.0, atol=5e-4)
    print(critic.get_state_action_value(0))