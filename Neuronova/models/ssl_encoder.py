# === models/ssl_encoder.py ===

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLTransformerEncoder(nn.Module):
    def __init__(self, input_dim, model_dim=64, nhead=4, num_layers=2, latent_dim=64, sequence_len=None):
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
def load_ssl_encoder(path, input_dim=250, model_dim=64, nhead=4, num_layers=2, latent_dim=64, device="cpu"):
    state_dict = torch.load(path, map_location=device)
    
    # 🔧 Dynamically adapt to checkpoint latent_dim and input_dim to prevent mismatch crashes
    if "fc_out.bias" in state_dict:
        chk_latent_dim = state_dict["fc_out.bias"].shape[0]
        if chk_latent_dim != latent_dim:
            latent_dim = chk_latent_dim

    if "input_proj.weight" in state_dict:
        chk_input_dim = state_dict["input_proj.weight"].shape[1]
        if chk_input_dim != input_dim:
            input_dim = chk_input_dim

    model = SSLTransformerEncoder(
        input_dim=input_dim,
        model_dim=model_dim,
        nhead=nhead,
        num_layers=num_layers,
        latent_dim=latent_dim
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()
 
 
class FusionEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=22):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        is_1d = x.ndim == 1
        if is_1d:
            x = x.unsqueeze(0)
        res = self.net(x)
        if is_1d:
            res = res.squeeze(0)
        return res
