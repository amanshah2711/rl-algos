
from .base_policy import Policy 
import numpy as np

class EpsilonGreedyPolicy(Policy):
    def __init__(self, critic, epsilon, action_sampler, rng):
        super().__init__()
        self.critic = critic
        self.epsilon = epsilon
        self.action_sampler = action_sampler
        self.rng = rng

    def get_action(self, obs):
        greedy_acts = np.argmax(self.critic.get_state_action_value(obs), axis=-1) # Shape : (*, )
        if greedy_acts.size == 1 :
            if self.rng.binomial(1, self.epsilon):
                greedy_acts = self.action_sampler()
        else:
            indices = self.rng.binomial(1, self.epsilon, size=greedy_acts.size)
            greedy_acts[indices] = np.array([self.action_sampler() for _ in range(len(indices))])
        return greedy_acts

