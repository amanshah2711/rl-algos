
from .base_policy import Policy 
import numpy as np

class EpsilonGreedyPolicy(Policy):
    def __init__(self, critic, obs_dim, epsilon, action_sampler, rng):
        super().__init__()
        self.critic = critic
        self.obs_dim = obs_dim
        self.epsilon = epsilon
        self.action_sampler = action_sampler
        self.rng = rng

    def get_action(self, obs):
        if np.asarray(obs).ndim == self.obs_dim or np.asarray(obs).ndim == 0:
            if self.rng.uniform() < self.epsilon:
                return self.action_sampler() 
            else:
                return np.argmax(self.critic.get_state_action_value(obs), axis=-1)
        else:
            indices = self.rng.binomial(1, self.epsilon, size=obs.shape[0])
            acts = np.argmax(self.critic.get_state_action_value(obs), axis=-1)
            acts[indices] = np.array([self.action_sampler() for _ in range(len(indices))])
            return acts
