import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

# === Dreamer PPO Policy (3 Actions: 0=Sell, 1=Hold, 2=Buy) ===
class DreamerPPOPolicy(nn.Module):
    def __init__(self, obs_dim=32, action_dim=3, hidden_dim=64):
        super(DreamerPPOPolicy, self).__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        if isinstance(x, tuple):
            x = x[0]
        logits = self.net(x)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
        logits = logits.clamp(-20, 20)
        return logits

    def get_dist(self, x, temperature=1.0):
        logits = self.forward(x)
        temperature = max(temperature, 1e-3)
        scaled_logits = logits / temperature
        scaled_logits = torch.nan_to_num(scaled_logits, nan=0.0, posinf=1e6, neginf=-1e6)
        return Categorical(logits=scaled_logits)

    def sample_action(self, x, temperature=1.0):
        dist = self.get_dist(x, temperature)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        # === Confidence Metric ===
        probs = dist.probs.detach()
        probs = probs / probs.sum(dim=-1, keepdim=True)  # ensure normalized
        confidence = torch.max(probs, dim=-1).values

        return action, log_prob, confidence

    def evaluate_actions(self, x, actions, temperature=1.0):
        dist = self.get_dist(x, temperature)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        # === Confidence per given action ===
        probs = dist.probs.detach()
        probs = probs / probs.sum(dim=-1, keepdim=True)  # ensure normalized
        confidence = torch.gather(probs, 1, actions.unsqueeze(-1)).squeeze(-1)

        return log_probs, entropy, confidence
    
    def predict(self, obs, temperature=1.0):
        if isinstance(obs, np.ndarray):
            x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        elif isinstance(obs, torch.Tensor):
            x = obs.unsqueeze(0) if obs.dim() == 1 else obs
            x = x.float()
        else:
            raise ValueError("Unsupported obs type: %s" % type(obs))
        action, _, confidence = self.sample_action(x, temperature)
        # Detach and convert to Python types for use outside torch/no_grad context
        return int(action.item()), float(confidence.item())


# === Value Network ===
class DreamerValueNet(nn.Module):
    def __init__(self, obs_dim=32, hidden_dim=64):
        super(DreamerValueNet, self).__init__()
        self.value_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        if isinstance(x, tuple):
            x = x[0]
        value = self.value_net(x)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
        return value.squeeze(-1)  # shape: (batch,)
