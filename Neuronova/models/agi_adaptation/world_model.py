# === world_model.py ===
import torch
import torch.nn as nn
import torch.nn.functional as F

# === World Model ===
class WorldModel(nn.Module):
    def __init__(self, input_dim=22, latent_dim=32, hidden_dim=64):
        super(WorldModel, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder: maps input → latent
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        # Recurrent transition model: latent + action → next latent
        self.rnn = nn.GRUCell(latent_dim + 1, latent_dim)

        # Decoder: latent → imagined features
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, obs):
        """Encode observation to latent space."""
        latent = self.encoder(obs)
        if isinstance(latent, tuple):
            latent = latent[0]
        return latent

    def transition(self, latent, action):
        """Predict next latent given current latent and action."""
        if isinstance(action, tuple):
            action = action[0]
        action = action.view(-1, 1)  # ensure correct shape
        rnn_input = torch.cat([latent, action], dim=-1)
        latent_next = self.rnn(rnn_input, latent)
        if isinstance(latent_next, tuple):
            latent_next = latent_next[0]
        return latent_next

    def decode(self, latent):
        """Decode latent state to observable features."""
        output = self.decoder(latent)
        if isinstance(output, tuple):
            output = output[0]
        return output

    def forward(self, obs, action):
        """Full pipeline: obs → latent → transition → decoded output"""
        latent = self.encode(obs)
        latent_next = self.transition(latent, action)
        decoded = self.decode(latent_next)
        return decoded
