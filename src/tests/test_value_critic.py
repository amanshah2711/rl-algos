
from src.critics.value_critic import DeepValueCritic
import numpy as np

def test_env1():
    critic = DeepValueCritic(obs_dim=1,
                              hidden_layer_dim=2,
                                num_hidden_layers=1,
                                  discount_factor=1.0,
                                    lr=1e-3, gradient_steps_per_update=1000
                                    )

    batch_size = 64
    obses = np.zeros((batch_size, 1))
    acts = np.zeros((batch_size,)) # There is only one possible policy in this environment so the value function w.r.t to this policy is the only value function
    rewards = np.ones((batch_size,))
    next_obses = np.zeros((batch_size, 1))
    terminals = np.ones((batch_size))

    for _ in range(10):
      critic.update(obses, rewards, next_obses, terminals)

    v0 = critic.get_value((np.zeros((1,1)))).squeeze()
    np.testing.assert_allclose(v0, 1.0, atol=5e-4)
    print(critic.get_value(np.zeros((1, 1))))

def test_env2():
    critic = DeepValueCritic(obs_dim=2,
                              hidden_layer_dim=2,
                                num_hidden_layers=1,
                                  discount_factor=1.0,
                                    lr=1e-3, gradient_steps_per_update=10_000
                                    )
    batch_size = 64

    obses = np.zeros((batch_size,), dtype=np.int32)
    obses[batch_size // 2 + 1:] = 1
    obses = np.eye(2)[obses]

    acts = np.zeros((batch_size,))

    rewards = np.zeros((batch_size, ))
    rewards[batch_size // 2 + 1:] = 1.0

    next_obses = np.ones((batch_size,), dtype=np.int32)
    next_obses[batch_size // 2 + 1:] = 0
    next_obses = np.eye(2)[next_obses]

    terminals = np.ones((batch_size,))

    critic.update(obses, rewards, next_obses, terminals)

    print(critic.get_value(np.array([[1,0], [0, 1]])))

def test_env3():

    critic = DeepValueCritic(obs_dim=2,
                              hidden_layer_dim=8,
                                num_hidden_layers=1,
                                  discount_factor=0.5,
                                    lr=1e-3, gradient_steps_per_update=10_000
                                    )
    batch_size = 64

    obses = np.zeros((batch_size,), dtype=np.int32)
    obses[batch_size // 2 + 1:] = 1
    obses = np.eye(2)[obses]

    acts = np.zeros((batch_size, ))

    rewards = np.zeros((batch_size, ))
    rewards[batch_size // 2 + 1:] = 1.0

    next_obses = np.ones((batch_size,), dtype=np.int32)
    next_obses = np.eye(2)[next_obses]

    terminals = np.zeros((batch_size,))
    terminals[batch_size // 2 + 1:] = 1.0

    for _ in range(10):
      critic.update(obses, rewards, next_obses, terminals)

    print('great', critic.get_value(np.array([[1,0]])))
    print('googly moogly', critic.get_value(np.array([[0,1]])))

def test4():
    critic = DeepValueCritic(obs_dim=1,
                              hidden_layer_dim=8,
                                num_hidden_layers=1,
                                  discount_factor=0.5,
                                    lr=1e-3, gradient_steps_per_update=1000
                                    )
    batch_size = 64
    obses = np.zeros((batch_size, 1), dtype=np.int32)

    acts = np.zeros((batch_size,))
    acts[batch_size//2+1:] = 1

    rewards = np.zeros((batch_size,))
    rewards[batch_size//2+1:] = 1.0

    next_obses = np.zeros((batch_size, 1), dtype=np.int32)

    terminals = np.ones((batch_size,))

    for _ in range(10):
      critic.update(obses, rewards, next_obses, terminals)
