# === darwin_train_world_model.py ===
import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from datetime import datetime

# === Setup ===
ROOT = "Neuronova"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.agi_adaptation.world_model import WorldModel
from models.ssl_encoder import SSLTransformerEncoder
from utils.logger import logger as _log
from utils.io_utils import load_csv_data

# === Load Config ===
def load_config(config_path):
    print("darwin_train_world/load_config")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

# === Save Model ===
def save_model(model, output_path):
    print("darwin_train_world/save_model")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)
    _log.success(f"✅ World model saved: {output_path}")

# === Train Function ===
def train_darwin_world_model(config_path):
    print("darwin_train_world/train_darwin_world_model")
    config = load_config(config_path)
    agent_id = config.get("agent_id", f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    # === Select symbol & timeframe ===
    tf_list = config.get("data", {}).get("symbol_timeframes", [])
    if not tf_list:
        _log.error("No symbol_timeframes found in config.")
        return
    symbol = tf_list[0]["symbol"]
    timeframe = tf_list[0]["timeframe"]

    # === Config extraction ===
    encoder_cfg = config.get("encoder", {})
    world_cfg = config.get("world_model", {})
    use_ssl = encoder_cfg.get("use_ssl_encoder", True)

    encoder_dim = encoder_cfg.get("output_dim", 22)
    raw_dim = encoder_cfg.get("input_dim", 232)
    latent_dim = world_cfg.get("latent_dim", 32)
    hidden_dim = world_cfg.get("hidden_dim", 128)
    batch_size = world_cfg.get("batch_size", 64)
    epochs = world_cfg.get("epochs", 40)
    lr = world_cfg.get("lr", 0.001)

    encoder_path = os.path.join(ROOT, encoder_cfg.get("path", "models/ssl_encoders"), f"{symbol}_{timeframe}_encoder.pth")
    csv_path = os.path.join(ROOT, "data", f"{symbol}/{timeframe}/indicators_mtf.csv")

    try:
        df = load_csv_data(csv_path)
    except Exception as e:
        _log.error(f"Failed to load CSV: {csv_path} | {e}")
        return

    df = df.select_dtypes(include=[np.number]).dropna()
    if df.shape[1] > raw_dim:
        df = df.iloc[:, :raw_dim]
    elif df.shape[1] < raw_dim:
        _log.error(f"Feature mismatch: expected {raw_dim}, got {df.shape[1]}")
        return

    obs = torch.tensor(df.values, dtype=torch.float32)

    # === SSL Encoder ===
    if use_ssl:
        if not os.path.isfile(encoder_path):
            _log.error(f"SSL Encoder missing: {encoder_path}")
            return
        encoder = SSLTransformerEncoder(input_dim=raw_dim, latent_dim=encoder_dim).to("cpu")
        encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
        encoder.eval()
        with torch.no_grad():
            obs = encoder(obs.unsqueeze(1)).squeeze(1)

    # === Setup Model ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs = obs.to(device)

    model = WorldModel(
        input_dim=encoder_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # === DataLoader ===
    x = obs[:-1]
    y = obs[1:]
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        for xb, yb in loader:
            z = model.encode(xb)
            dummy_action = torch.zeros((z.shape[0], 1), device=device)
            z_next = model.transition(z, dummy_action)
            decoded = model.decode(z_next)
            loss = F.mse_loss(decoded, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        _log.info(f"🧠 {agent_id} | Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f}")

    model_name = f"{agent_id}_world_model.pth"
    model_path = os.path.join("models", "darwin", "world_models", model_name)
    save_model(model, model_path)

# === CLI Runner ===
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to agent config")
    args = parser.parse_args()

    train_darwin_world_model(args.config)
