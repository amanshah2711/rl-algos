
from .mlp_policy import MLPPolicy
import torch
import torch.nn as nn
from torch import optim
from ..utils.neural_nets import create_mlp, one_hot_state_encoder
import torch.nn.functional as F
import numpy as np

from numpy.typing import NDArray

from torch.distributions import Categorical

class PGPolicy(MLPPolicy):
    def __init__(self, discrete, obs_dim, hidden_layer_dim, act_dim, num_hidden_layers, lr):
        # assume a discrete action space and discrete observation space
        # for frozen lake we will consider a simple two layer MLP
        super().__init__()
        if discrete:
            self.encoder = lambda obs : one_hot_state_encoder(obs, obs_dim)
        else:
            self.encoder = lambda obs : obs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.logits_net = create_mlp(input_dim=obs_dim, 
                                 hidden_layer_dim=hidden_layer_dim, 
                                 output_dim=act_dim, 
                                 num_hidden_layers=num_hidden_layers)
        self.optimizer = optim.Adam(self.logits_net.parameters(), lr)

    def sample_action(self, obs) -> int:
        with torch.no_grad():
            logits = self(torch.as_tensor(self.encoder(obs), dtype=torch.float))  
        if np.ndim(obs) == 0 or np.ndim(obs) == self.obs_dim:
            return Categorical(logits=logits).sample().item()
        else:
            return Categorical(logits=logits).sample().numpy()
 
    def get_action(self, obs) -> int:
        with torch.no_grad():
            logits = self(torch.as_tensor(self.encoder(obs), dtype=torch.float)) # Shape (*, obs_dim) in, (*, act_dim)
        if np.ndim(obs) == 0 or np.ndim(obs) == self.obs_dim:
            return torch.argmax(logits).item()
        else:
            return torch.argmax(logits, dim=-1).numpy()

    def update(self, obses : NDArray, acts : NDArray, weights : NDArray) -> None:

        obses = torch.from_numpy(self.encoder(obses)).to(torch.float) # Shape : (num_transitions, obs_dim)
        acts = torch.from_numpy(acts).to(torch.long) # Shape : (num_transitions, )
        weights = torch.from_numpy(weights).to(torch.float) # Shape : (num_transitions, )

        self.optimizer.zero_grad()

        logits = self(obses)      # Shape : (num_transitions, act_dim)
        ac_dist = Categorical(logits=logits)  # batch shape for this distribution is (num_transitions, )
        log_likelihood = ac_dist.log_prob(acts) # Shape : (num_transitions, )
        pseudo_loss = (-log_likelihood * weights).mean() # Not a loss in the truest sense, simply a function whose gradient is the PG gradient

        pseudo_loss.backward()
        self.optimizer.step()

        return {'train/actor_loss' : pseudo_loss.item()}

    def forward(self, obs):
        return self.logits_net(obs)
