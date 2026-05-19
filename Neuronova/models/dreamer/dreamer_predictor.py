# === dreamer_predictor.py ===
import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, timedelta

# === Path Setup ===
ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# === Imports ===
from models.ssl_encoder import SSLTransformerEncoder
from models.agi_adaptation.world_model import WorldModel
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from utils.io_utils import load_csv_data
from utils.logger import _log

# === Load Config ===
CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# === Hyperparameters ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_SSL_ENCODER = config["encoder"]["use_ssl_encoder"]
ENCODER_PATH = config["encoder"]["path"]
WORLD_MODEL_PATH = config["world_model"]["path"]
POLICY_PATH = config["ppo"]["policy_path"]
INPUT_DIM = config["encoder"]["output_dim"] if USE_SSL_ENCODER else config["env"]["raw_input_dim"]
LATENT_DIM = config["world_model"]["latent_dim"]
SYMBOLS = config["ppo"]["symbols"]
REAL_DATA_PATH = config["paths"]["real_data"]
PREDICTION_HORIZON = config["imagination"]["horizon"]
SAVE_PATH = os.path.join(ROOT, "predictions")

os.makedirs(SAVE_PATH, exist_ok=True)

# === Load SSL Encoder (Optional) ===
encoder = None
if USE_SSL_ENCODER:
    encoder = SSLTransformerEncoder(input_dim=config["encoder"]["input_dim"], output_dim=INPUT_DIM).to(DEVICE)
    encoder.load_state_dict(torch.load(ENCODER_PATH, map_location=DEVICE))
    encoder.eval()
    _log.info("🔗 Loaded SSL Encoder")

# === Load World Model ===
world_model = WorldModel(input_dim=INPUT_DIM, latent_dim=LATENT_DIM).to(DEVICE)
world_model.load_state_dict(torch.load(WORLD_MODEL_PATH, map_location=DEVICE))
world_model.eval()
_log.info("🌍 Loaded World Model")

# === Load PPO Policy ===
policy = DreamerPPOPolicy(latent_dim=LATENT_DIM).to(DEVICE)
policy.load_state_dict(torch.load(POLICY_PATH, map_location=DEVICE))
policy.eval()
_log.info("🧠 Loaded PPO Policy")

# === Predict Future from Live Data ===
def predict_from_observation(symbol):
    path = os.path.join(REAL_DATA_PATH, f"{symbol}_live_rl_input.csv")
    df = load_csv_data(path)
    if df.empty:
        _log.warning(f"⚠️ No data for {symbol}")
        return None

    obs = torch.tensor(df.values, dtype=torch.float32).to(DEVICE)
    if USE_SSL_ENCODER:
        with torch.no_grad():
            obs = encoder(obs)

    with torch.no_grad():
        latent = world_model.encode(obs[-1].unsqueeze(0))  # last obs
        timestamp_start = datetime.now()

        records = []

        for step in range(PREDICTION_HORIZON):
            action = policy(latent)
            next_latent = world_model.transition(latent, action)
            reward = torch.norm(next_latent, dim=1)

            record = {
                "timestamp": (timestamp_start + timedelta(minutes=step)).strftime("%Y-%m-%d %H:%M:%S"),
                "step": step + 1,
                "reward": reward.item(),
                "action": action.squeeze().cpu().numpy().item() if action.numel() == 1 else action.squeeze().cpu().numpy(),
                **{f"latent_{i}": val for i, val in enumerate(latent.squeeze().cpu().numpy())}
            }

            records.append(record)
            latent = next_latent

        return pd.DataFrame(records)

# === Main Inference Loop ===
def run_predictions():
    for symbol in SYMBOLS:
        df = predict_from_observation(symbol)
        if df is None:
            continue

        output_path = os.path.join(SAVE_PATH, f"{symbol}_dreamer_output.csv")
        df.to_csv(output_path, index=False)
        _log.success(f"✅ Saved Dreamer predictions for {symbol} to {output_path}")

# === Entry Point ===
if __name__ == "__main__":
    run_predictions()
