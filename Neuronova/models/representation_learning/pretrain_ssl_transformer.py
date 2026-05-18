import torch
import torch.nn as nn
import torch.nn.functional as F


# === Transformer Encoder for SSL ===
class SSLTransformerEncoder(nn.Module):
    def __init__(self, input_dim, model_dim=64, nhead=4, num_layers=2, latent_dim=22, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # 💡 for better stability
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(model_dim)  # 🔧 stabilize output
        self.output_proj = nn.Linear(model_dim, input_dim)
        self.latent_proj = nn.Linear(model_dim, latent_dim)

    def forward(self, x):
        x = self.input_proj(x)            # [B, Seq, model_dim]
        x = self.transformer(x)           # [B, Seq, model_dim]
        x = self.norm(x)                  # ✅ normalize output
        x = self.output_proj(x)           # [B, Seq, input_dim]
        return x

    def extract_features(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        x = self.norm(x)
        x = x.mean(dim=1)                 # [B, model_dim]
        x = self.latent_proj(x)
        return x


# === Dreamer-Compatible Wrapper ===
class SSLFeatureEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.extract_features(x)

    @staticmethod
    def load_from_config(cfg: dict, symbol: str):
        model_path = cfg["model_paths"][symbol]
        input_dim = cfg["input_dim"]
        latent_dim = cfg.get("output_dim", 22)
        model_dim = cfg.get("model_dim", 64)
        nhead = cfg.get("nhead", 4)
        num_layers = cfg.get("num_layers", 2)
        dropout = cfg.get("dropout", 0.1)

        model = SSLTransformerEncoder(
            input_dim=input_dim,
            model_dim=model_dim,
            nhead=nhead,
            num_layers=num_layers,
            latent_dim=latent_dim,
            dropout=dropout
        )

        try:
            state_dict = torch.load(model_path, map_location="cpu")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"[WARN] ⚠️ Encoder loaded with relaxed matching. Missing: {missing}, Unexpected: {unexpected}")
        except Exception as e:
            print(f"[ERROR] 🚨 Failed to load encoder weights for {symbol}: {e}")

        model.eval()
        return SSLFeatureEncoder(model)
