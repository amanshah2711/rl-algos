
from .mlp_policy import MLPPolicy
import torch
import torch.nn as nn
from torch import optim
from ..utils.neural_nets import create_mlp, one_hot_state_encoder
import numpy as np

from numpy.typing import NDArray

from torch.distributions import Categorical

class PGPolicy(MLPPolicy):
    def __init__(self, discrete_obs, discrete_act, obs_dim, hidden_layer_dim, act_dim, num_hidden_layers, lr):
        super().__init__()
        self.encoder = (lambda obs : one_hot_state_encoder(obs, obs_dim)) if discrete_obs else (lambda obs : obs)
        if discrete_act: 
            self.logits_net = create_mlp(input_dim=obs_dim, 
                                    hidden_layer_dim=hidden_layer_dim, 
                                    output_dim=act_dim, 
                                    num_hidden_layers=num_hidden_layers)
            self.optimizer = optim.Adam(self.logits_net.parameters(), lr)
        else:
            self.mean_net = create_mlp(input_dim=obs_dim,
                                       hidden_layer_dim=hidden_layer_dim,
                                       output_dim=act_dim,
                                       num_hidden_layers=num_hidden_layers)
            self.log_std = nn.Parameter(torch.zeros(act_dim))
            self.optimizer = optim.Adam([self.log_std, *self.mean_net.parameters()], lr)
        self.discrete_act = discrete_act
        self.obs_dim = obs_dim
        self.act_dim = act_dim

    def sample_action(self, obs) -> int:
        if self.discrete_act:
            with torch.no_grad():
                logits = self(torch.as_tensor(self.encoder(obs), dtype=torch.float))  
            if np.ndim(obs) == 0 or np.ndim(obs) == self.obs_dim:
                return Categorical(logits=logits).sample().item()
            else:
                return Categorical(logits=logits).sample().numpy()
        else:
            with torch.no_grad():
                dist = torch.distributions.Independent(
                    torch.distributions.Normal(self.mean_net(torch.as_tensor(obs, dtype=torch.float)), scale=torch.exp(self.log_std)),
                    1
                )
                return dist.sample().numpy()
 
    def get_action(self, obs) -> int:
        if self.discrete_act:
            with torch.no_grad():
                logits = self.logits_net(torch.as_tensor(self.encoder(obs), dtype=torch.float)) # Shape (*, obs_dim) in, (*, act_dim)
            if np.ndim(obs) == 0 or np.ndim(obs) == self.obs_dim:
                return torch.argmax(logits).item()
            else:
                return torch.argmax(logits, dim=-1).numpy()
        else:
            with torch.no_grad():
                return self.mean_net(torch.as_tensor(self.encoder(obs), dtype=torch.float)).numpy()

    def update(self, obses : NDArray, acts : NDArray, weights : NDArray) -> None:

        obses = torch.from_numpy(self.encoder(obses)).to(torch.float) # Shape : (num_transitions, obs_dim)
        acts = torch.from_numpy(acts).to(torch.long) # Shape : (num_transitions, )
        weights = torch.from_numpy(weights).to(torch.float) # Shape : (num_transitions, )

        self.optimizer.zero_grad()

        if self.discrete_act:
            logits = self.logits_net(obses)
            ac_dist = Categorical(logits=logits)  # batch shape for this distribution is (num_transitions, )
        else:
            ac_dist = torch.distributions.Independent(
                    torch.distributions.Normal(self.mean_net(obses), scale=torch.exp(self.log_std)),
                    1
                )
        log_likelihood = ac_dist.log_prob(acts) # Shape : (num_transitions, )
        pseudo_loss = (-log_likelihood * weights).mean() # Not a loss in the truest sense, simply a function whose gradient is the PG gradient

        pseudo_loss.backward()
        self.optimizer.step()

        return {'train/actor_loss' : pseudo_loss.item()}