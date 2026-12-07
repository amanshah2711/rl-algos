from src.critics.tabular_q_critic import TabularQCritic
import numpy as np

def test_env1():
    # env1 has only 1 action, 1 observation, terminates in 1 timestep with reward 1
    critic = TabularQCritic(
        obs_dim=1,
        act_dim=1,
        learning_rate=1e-3,
        discount_factor=0.5
    )

    num_transitions = 8096
    rng = np.random.default_rng()
    perm = rng.permutation(num_transitions)

    obses = np.zeros((num_transitions, ), dtype=np.int32)
    acts = np.zeros((num_transitions, ), dtype=np.int32)
    rewards = np.ones((num_transitions,))
    next_obses = np.zeros((num_transitions, ), dtype=np.int32)
    terminals = np.ones((num_transitions, ))

    for obs, act, reward, next_obs, terminal in zip(obses[perm], acts[perm], rewards[perm], next_obses[perm], terminals[perm]):
        critic.update(obs, act, reward, next_obs, terminal)

    q00 = critic.get_state_action_value(0)
    print('env1 tabular' , q00)
    np.testing.assert_allclose(q00, 1.0, atol=5e-4)

def test_env2():
    critic = TabularQCritic(
        obs_dim=2,
        act_dim=1,
        learning_rate=1e-3,
        discount_factor=0.5
    )
    num_transitions = 8096 
    rng = np.random.default_rng()
    perm = rng.permutation(num_transitions)

    obses = np.zeros((num_transitions, ), dtype=np.int32)
    obses[num_transitions// 2 + 1:] = 1

    acts = np.zeros((num_transitions, ), dtype=np.int32)

    rewards = np.zeros((num_transitions, ))
    rewards[num_transitions // 2 + 1:] = 1.0

    next_obses = np.zeros((num_transitions, ), dtype=np.int32)
    next_obses[num_transitions//2+1:] = 0

    terminals = np.ones((num_transitions, ))

    for obs, act, reward, next_obs, terminal in zip(obses[perm], acts[perm], rewards[perm], next_obses[perm], terminals[perm]):
        critic.update(obs, act, reward, next_obs, terminal)

    q00, q10 = critic.get_state_action_value(np.array([0, 1])).squeeze()
    np.testing.assert_allclose(q00, 0.0, atol=5e-4)
    np.testing.assert_allclose(q10, 1.0, atol=5e-4)
    print('env2', q00)
    print('env2', q10)


def test_env3():
    critic = TabularQCritic(
        obs_dim=2,
        act_dim=1,
        learning_rate=1e-3,
        discount_factor=0.5
    )

    rng = np.random.default_rng()
    num_transitions = 50_000 
    perm = rng.permutation(num_transitions)

    obses = np.zeros((num_transitions, ), dtype=np.int32)
    obses[num_transitions // 2 + 1:] = 1

    acts = np.zeros((num_transitions, ), dtype=np.int32)

    rewards = np.zeros((num_transitions,))
    rewards[num_transitions // 2 + 1:] = 1

    next_obses = np.ones((num_transitions, ), dtype=np.int32)
    next_obses[num_transitions // 2 + 1:] = 0

    terminals = np.zeros((num_transitions,))
    terminals[num_transitions // 2 + 1:] = 1

    for obs, act, reward, next_obs, terminal in zip(obses[perm], acts[perm], rewards[perm], next_obses[perm], terminals[perm]):
        critic.update(obs, act, reward, next_obs, terminal)

    q00, q10 = critic.get_state_action_value(np.array([0,1])).squeeze()
    np.testing.assert_allclose(q00, 0.5, atol=5e-4)
    np.testing.assert_allclose(q10, 1.0, atol=5e-4)
    print('env3', q00)
    print('env3', q10)


def test_env4():

    critic = TabularQCritic(
        obs_dim=1,
        act_dim=2,
        learning_rate=1e-3,
        discount_factor=0.5
    )

    num_transitions = 50_000 
    rng = np.random.default_rng()
    perm = rng.permutation(num_transitions)

    obses = np.zeros((num_transitions, ), dtype=np.int32)

    acts = np.zeros((num_transitions, ), dtype=np.int32)
    acts[num_transitions//2+1:] = 1

    rewards = np.ones((num_transitions,))
    rewards[num_transitions//2+1:] = -1

    next_obses = np.zeros((num_transitions, ), dtype=np.int32)
    terminals = np.ones((num_transitions))

    for obs, act, reward, next_obs, terminal in zip(obses[perm], acts[perm], rewards[perm], next_obses[perm], terminals[perm]):
        critic.update(obs, act, reward, next_obs, terminal)

    q00, q01 = critic.get_state_action_value(0).squeeze()
    np.testing.assert_allclose(q00, 1.0, atol=5e-4)
    np.testing.assert_allclose(q01, -1.0, atol=5e-4)
    print(critic.get_state_action_value(0))