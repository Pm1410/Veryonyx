# === train_world_model.py ===
import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# === Path Setup ===
# Dynamically resolve PROJECT_ROOT relative to this file
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../../.."))
os.chdir(PROJECT_ROOT)

ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

# === Imports ===
from models.agi_adaptation.world_model import WorldModel
from models.ssl_encoder import SSLTransformerEncoder
from utils.logger import logger as _log
from utils.io_utils import load_csv_data

# === Load Config ===
CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# === Hyperparameters ===
USE_SSL_ENCODER = config["encoder"]["use_ssl_encoder"]
ENCODER_BASE_PATH = os.path.join(ROOT, config["encoder"]["path"])
RAW_INPUT_DIM = config["encoder"]["input_dim"]
ENCODED_DIM = config["encoder"]["output_dim"]
LATENT_DIM = 128  # Scaled up to 128D representation alignment (D-02)
HIDDEN_DIM = 128  # Scaled up to 128D representation alignment (D-02)
BATCH_SIZE = config["world_model"]["batch_size"]
EPOCHS = config["world_model"]["epochs"]
LEARNING_RATE = config["world_model"]["lr"]
SYMBOLS = config["world_model"]["symbols"]
DATA_PATH = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, config["world_model"]["path"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Train World Model Per Symbol-TF ===
def train_world_model_for(symbol: str, timeframe: str):
    _log.info(f"🌍 Training world model for {symbol}-{timeframe}")

    # === Load CSV / Parquet ===
    csv_path = os.path.join(DATA_PATH, f"{symbol}/{timeframe}/indicators_mtf.csv")
    parquet_path = os.path.join(DATA_PATH, f"{symbol}/{timeframe}/indicators_mtf.parquet")
    try:
        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
        else:
            df = load_csv_data(csv_path)
    except Exception as e:
        _log.debug(f"[SKIP] Failed to load data: {csv_path} or {parquet_path} | {e}")
        return

    if df.empty or df.shape[0] < 2:
        _log.debug(f"[SKIP] Not enough rows in data: {csv_path} or {parquet_path}")
        return

    df = df.select_dtypes(include=[np.number]).dropna()
    df = df.astype(np.float32)
    original_dim = df.shape[1]

    if original_dim > RAW_INPUT_DIM:
        df = df.iloc[:, :RAW_INPUT_DIM]
    elif original_dim < RAW_INPUT_DIM:
        _log.debug(f"[SKIP] Feature mismatch: expected {RAW_INPUT_DIM}, got {original_dim}")
        return

    obs = torch.tensor(df.values, dtype=torch.float32)

    # === Apply SSL Encoder (if enabled) ===
    if USE_SSL_ENCODER:
        encoder_filename = f"{symbol}_{timeframe}_encoder.pth"
        encoder_path = os.path.normpath(os.path.join(ENCODER_BASE_PATH, encoder_filename))

        if not os.path.isfile(encoder_path):
            _log.debug(f"[SKIP] Encoder not found: {encoder_path}")
            return

        from models.ssl_encoder import load_ssl_encoder
        try:
            encoder = load_ssl_encoder(
                encoder_path,
                input_dim=RAW_INPUT_DIM,
                model_dim=config["encoder"].get("model_dim", 64),
                nhead=config["encoder"].get("nhead", 4),
                num_layers=config["encoder"].get("num_layers", 2),
                latent_dim=ENCODED_DIM,
                device="cpu"
            )
            chk_input_dim = encoder.input_proj.in_features
            if obs.shape[1] > chk_input_dim:
                obs = obs[:, :chk_input_dim]
            elif obs.shape[1] < chk_input_dim:
                pad = torch.zeros((obs.shape[0], chk_input_dim - obs.shape[1]), dtype=obs.dtype, device=obs.device)
                obs = torch.cat([obs, pad], dim=1)
        except Exception as e:
            _log.debug(f"[SKIP] Encoder load error: {e}")
            return

        encoder.eval()
        with torch.no_grad():
            obs_cpu = obs.unsqueeze(1).to("cpu")     # [B, 1, chk_input_dim]
            encoded = encoder(obs_cpu).squeeze(1)    # [B, 128]
            obs = encoded.to(DEVICE)

    if obs.shape[1] != ENCODED_DIM:
        _log.debug(f"[SKIP] Encoded shape mismatch: got {obs.shape[1]}, expected {ENCODED_DIM}")
        return

    # === Build World Model ===
    world_model = WorldModel(
        input_dim=ENCODED_DIM,
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM
    ).to(DEVICE)

    optimizer = torch.optim.Adam(world_model.parameters(), lr=LEARNING_RATE)

    x = obs[:-1]
    y = obs[1:]
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for x_batch, y_batch in loader:
            latent = world_model.encode(x_batch)
            dummy_action = torch.zeros((latent.shape[0], 3), device=DEVICE)
            next_latent = world_model.transition(latent, dummy_action)
            decoded = world_model.decode(next_latent)

            loss = F.mse_loss(decoded, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        _log.info(f"🧠 {symbol}-{timeframe} | Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")

    # === Save Trained Model ===
    model_dir = os.path.join(ROOT, "models", "trained", "Assets", symbol, timeframe, "Reinforcement Learning", "world_model")
    os.makedirs(model_dir, exist_ok=True)
    model_filename = f"{symbol}_{timeframe}_world_model.pth"
    model_path = os.path.join(model_dir, model_filename)
    torch.save(world_model.state_dict(), model_path)
    _log.success(f"✅ World model saved: {model_path}")

# === Entry Point ===
if __name__ == "__main__":
    for entry in SYMBOLS:
        symbol = entry["symbol"] if isinstance(entry, dict) else entry
        timeframe = entry["timeframe"] if isinstance(entry, dict) else "15m"
        train_world_model_for(symbol, timeframe)
