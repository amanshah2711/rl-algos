
from probe_envs import env1
from gymnasium import gym

from critics.value_critic import DeepValueCritic

def test_value_critic():
    env = gym.make('Env1-v0')
    critic = DeepValueCritic(obs_dim=1,
                              hidden_layer_dim=2,
                                num_hidden_layers=1,
                                  discount_factor=1.0,
                                    lr=1e-3, gradient_steps_per_update=10
                                    )

