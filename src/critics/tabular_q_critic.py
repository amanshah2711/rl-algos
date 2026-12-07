
from src.critics.base_critic import Critic
import numpy as np

class TabularQCritic(Critic):
    def __init__(self, obs_dim, act_dim, discount_factor, learning_rate):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.discount_factor = discount_factor
        self.learning_rate = learning_rate
        self.table = np.zeros((obs_dim, act_dim))
        
    def get_state_action_value(self, obs): # (*)
        return self.table[obs]

    def update(self, obs, act, reward, next_obs, terminal):
        td_error = reward + (1 - terminal) * self.discount_factor * np.max(self.table[next_obs]) - self.table[obs, act]
        self.table[obs, act] = self.table[obs,act] + self.learning_rate * td_error

        return {
            'TD(0) error' : td_error
                }
