# === models/ssl_encoder.py ===

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLTransformerEncoder(nn.Module):
    def __init__(self, input_dim, model_dim=64, nhead=4, num_layers=2, latent_dim=22, sequence_len=None):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=model_dim * 4,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_out = nn.Linear(model_dim, latent_dim)


    def forward(self, x):
        """
        Args:
            x: [B, T, input_dim]
        Returns:
            z: [B, latent_dim]
        """
        x = self.input_proj(x)        # [B, T, model_dim]
        x = self.transformer(x)       # [B, T, model_dim]
        x = x.transpose(1, 2)         # [B, model_dim, T]
        x = self.pool(x).squeeze(-1)  # [B, model_dim]
        z = self.fc_out(x)            # [B, latent_dim]
        return z


# === Utility loader for inference ===
def load_ssl_encoder(path, input_dim=232, model_dim=64, nhead=4, num_layers=2, latent_dim=22, device="cpu"):
    model = SSLTransformerEncoder(
        input_dim=input_dim,
        model_dim=model_dim,
        nhead=nhead,
        num_layers=num_layers,
        latent_dim=latent_dim
    )
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


class FusionEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=22):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)
