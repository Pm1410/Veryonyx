import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import numpy as np
import yaml

# Ensure both 'models' and project root are in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(MODELS_DIR, ".."))

if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ssl_encoder import SSLTransformerEncoder
from ssl_dataset import SequenceDataset
from utils.logger import info as _log


# === VICReg-style SSL loss ===
class VICRegLoss(nn.Module):
    def __init__(self, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0, eps=1e-4):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.eps = eps

    def forward(self, x, y):
        repr_loss = ((x - y) ** 2).mean()

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)

        std_x = torch.sqrt(x.var(dim=0) + self.eps)
        std_y = torch.sqrt(y.var(dim=0) + self.eps)
        std_loss = torch.mean(torch.relu(1 - std_x)) + torch.mean(torch.relu(1 - std_y))

        cov_x = (x.T @ x) / (x.size(0) - 1)
        cov_y = (y.T @ y) / (y.size(0) - 1)
        cov_loss = self.off_diagonal(cov_x).pow(2).sum() / x.size(1) + \
                   self.off_diagonal(cov_y).pow(2).sum() / y.size(1)

        loss = self.sim_coeff * repr_loss + self.std_coeff * std_loss + self.cov_coeff * cov_loss
        return loss

    def off_diagonal(self, x):
        n, m = x.size()
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


# === Clean input to 232 features
def trim_input_columns(df, expected_dim=232):
    ignore_cols = [
        "timestamp", "latent_pc_1", "latent_pc_2", "latent_pc_3",
        "latent_pc_4", "latent_pc_5", "latent_regime",
        "volatility_regime"
    ]
    df = df.drop(columns=[col for col in df.columns if col in ignore_cols], errors='ignore')

    current_cols = df.columns.tolist()
    if len(current_cols) > expected_dim:
        _log(f"⚠️ Trimming {len(current_cols)} → {expected_dim} features")
        return df[current_cols[:expected_dim]]
    elif len(current_cols) < expected_dim:
        _log(f"⚠️ Padding {len(current_cols)} → {expected_dim} features")
        for i in range(expected_dim - len(current_cols)):
            df[f"pad_ssl_{i}"] = 0
        return df
    return df


def train_ssl_encoder(symbol, timeframe, input_path, output_path, config):
    _log(f"🔧 Training SSL encoder for {symbol}-{timeframe}")

    # === Config
    sequence_len = config["sequence_len"]
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    learning_rate = config["lr"]
    input_dim = config["input_dim"]
    latent_dim = config["output_dim"]
    model_dim = config.get("model_dim", 64)
    nhead = config.get("nhead", 4)
    num_layers = config.get("num_layers", 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"💻 Using device: {device}")
    torch.backends.cudnn.benchmark = True
    scaler = torch.amp.GradScaler(device=device.type)


    # === Load + Trim Data
    df = pd.read_parquet(input_path)
    df_trimmed = trim_input_columns(df, expected_dim=input_dim)
    data = df_trimmed.values.astype(np.float32)

    # === Normalize + Load Dataset
    scaler_data = StandardScaler()
    data_scaled = scaler_data.fit_transform(data)

    dataset = SequenceDataset(data_scaled, sequence_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=4
    )

    model = SSLTransformerEncoder(
        input_dim=input_dim,
        model_dim=model_dim,
        nhead=nhead,
        num_layers=num_layers,
        latent_dim=latent_dim
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = VICRegLoss()

    # === Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x in tqdm(loader, desc=f"📚 Epoch {epoch}/{epochs}"):
            x1 = x.clone().to(device).float()
            x2 = x.clone().to(device).float()

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type):

                z1 = model(x1)
                z2 = model(x2)
                loss = loss_fn(z1, z2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        _log(f"📉 Epoch {epoch} | Avg VICReg Loss: {avg_loss:.6f}")

    # === Save Model
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)
    _log(f"✅ Saved SSL encoder → {output_path}")

    # === Generate & Save Features for downstream models (LSTM, Transformer) ===
    _log(f"🧬 Encoding features for downstream deep models...")
    model.eval()
    all_features = []
    
    # Use non-shuffled loader for extraction
    extract_dataset = SequenceDataset(data_scaled, sequence_len)
    extract_loader = DataLoader(
        extract_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        drop_last=False, 
        num_workers=4
    )
    
    with torch.no_grad():
        for x in tqdm(extract_loader, desc="🧬 Encoding"):
            x = x.to(device).float()
            # Extract latent features from the encoder
            z = model(x)
            all_features.append(z.cpu().numpy())
            
    all_features = np.concatenate(all_features, axis=0)
    
    # Save to the specific path expected by train_lstm.py and train_transformer.py
    feature_dir = os.path.join(ROOT_DIR, "models", "deep", "ssl")
    os.makedirs(feature_dir, exist_ok=True)
    feature_path = os.path.join(feature_dir, f"encoder_{symbol}_{timeframe}_features.npy")
    np.save(feature_path, all_features)
    _log(f"✅ Saved latent features ({all_features.shape}) → {feature_path}")


# === CLI Entry ===
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, required=True)
    parser.add_argument("--timeframe", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/dreamer_config.yaml")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    ssl_cfg = config["encoder"]

    train_ssl_encoder(args.symbol, args.timeframe, args.input, args.output, ssl_cfg)


# python models/train_ssl_encoder.py --symbol BTCUSDT --timeframe 15m --input data/BTCUSDT/15m/indicators_mtf.csv python models/train_ssl_encoder.py --symbol BTCUSDT --timeframe 15m --input data/BTCUSDT/15m/indicators_mtf.csv --output models/trained/ssl/BTCUSDT_15m_encoder.pth