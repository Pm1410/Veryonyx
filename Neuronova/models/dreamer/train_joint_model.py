# === train_joint_model.py ===
import os
import sys
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# === Path Setup ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../../.."))
os.chdir(PROJECT_ROOT)

ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

# === Imports ===
from models.ssl_encoder import SSLTransformerEncoder
from models.agi_adaptation.world_model import WorldModel
from models.dreamer.dreamer_ppo import DreamerPPOPolicy, DreamerValueNet
from utils.logger import logger as _log  # assuming logger object imported as _log
from utils.io_utils import load_csv_data


# === Load Config ===
CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# === Hyperparameters ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = config["encoder"]["input_dim"]
ENCODED_DIM = config["encoder"]["output_dim"]
LATENT_DIM = config["world_model"]["latent_dim"]
HIDDEN_DIM = config["world_model"]["hidden_dim"]
SYMBOLS = config["ppo"]["symbols"]
INTERVALS = config["ppo"]["intervals"]
BATCH_SIZE = config["joint"]["batch_size"]
EPOCHS = config["joint"]["epochs"]
LR = config["joint"]["lr"]
DATA_PATH = os.path.join(ROOT, "data")

# === Build All Components ===
encoder = SSLTransformerEncoder(input_dim=INPUT_DIM, latent_dim=ENCODED_DIM).to(DEVICE)
world_model = WorldModel(input_dim=ENCODED_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
policy = DreamerPPOPolicy(obs_dim=LATENT_DIM).to(DEVICE)
value_net = DreamerValueNet(obs_dim=LATENT_DIM).to(DEVICE)

params = list(encoder.parameters()) + list(world_model.parameters()) + \
         list(policy.parameters()) + list(value_net.parameters())

optimizer = torch.optim.Adam(params, lr=LR)

# === PPO Loss Function ===
def compute_joint_loss(x_batch, y_batch):
    # Trim features if input has extra padding
    if x_batch.size(-1) > INPUT_DIM:
        x_batch = x_batch[:, :INPUT_DIM]
    if y_batch.size(-1) > INPUT_DIM:
        y_batch = y_batch[:, :INPUT_DIM]

    # Add sequence dimension and clamp inputs for stability
    x_batch_seq = x_batch.unsqueeze(1).clamp(-3.0, 3.0)  # [B, 1, INPUT_DIM]
    y_batch_seq = y_batch.unsqueeze(1).clamp(-3.0, 3.0)

    # Encode inputs
    encoded = encoder(x_batch_seq).squeeze(1)    # [B, ENCODED_DIM]
    latent = world_model.encode(encoded)         # [B, LATENT_DIM]

    # Transition step with dummy action
    dummy_action = torch.zeros((latent.size(0), 1), device=DEVICE)  # [B, 1]
    next_latent = world_model.transition(latent, dummy_action)      # [B, LATENT_DIM]

    # Decode predicted next observation
    predicted = world_model.decode(next_latent)      # [B, ENCODED_DIM]
    target = encoder(y_batch_seq).squeeze(1)         # [B, ENCODED_DIM]

    reconstruction_loss = F.mse_loss(predicted, target)

    # PPO components
    action_logits = policy(latent)      # [B, action_dim]
    value = value_net(latent).squeeze(-1)  # [B]

    with torch.no_grad():
        reward = torch.norm(next_latent - latent, dim=1)  # [B]
    advantage = reward - value.detach()  # [B]

    # Simple policy loss (can be improved with PPO surrogate loss if needed)
    policy_loss = -torch.mean(action_logits.mean(dim=1) * advantage)

    value_loss = F.mse_loss(value, reward)

    total_loss = reconstruction_loss + policy_loss + value_loss

    # Check for NaNs or infs to catch training instability
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        raise ValueError("NaN or Inf detected in total_loss during training!")

    return total_loss

# === Load All Raw Observations ===
def load_raw_observations(symbols):
    all_obs = []
    for symbol in symbols:
        for interval in INTERVALS:
            csv_path = os.path.join(DATA_PATH, f"{symbol}/{interval}/indicators_mtf.csv")
            parquet_path = os.path.join(DATA_PATH, f"{symbol}/{interval}/indicators_mtf.parquet")
            try:
                if os.path.exists(parquet_path):
                    import pandas as pd
                    df = pd.read_parquet(parquet_path)
                else:
                    df = load_csv_data(csv_path)
            except Exception as e:
                _log.error(f"❌ Failed to load {csv_path} or {parquet_path}: {e}")
                continue

            if df.empty:
                continue

            # Select only numeric columns to avoid dtype issues
            df = df.select_dtypes(include=[np.number])

            # Drop rows with NaNs
            df = df.dropna()
            if df.empty:
                continue

            # Convert values to float32
            df = df.astype(np.float32)

            obs = torch.tensor(df.values, dtype=torch.float32).to(DEVICE)
            all_obs.append(obs)

    if not all_obs:
        return None
    return torch.cat(all_obs, dim=0)

# === Main Joint Training ===
def train_joint_model():
    observations = load_raw_observations(SYMBOLS)
    if observations is None or len(observations) < 2:
        _log.error("❌ No sufficient data available for joint training.")
        return

    _log.info(f"📦 Loaded {observations.shape[0]} raw samples for joint training")

    x = observations[:-1]
    x = x[:, :INPUT_DIM]  # trim to expected input features
    y = observations[1:]
    y = y[:, :INPUT_DIM]

    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for x_batch, y_batch in loader:
            loss = compute_joint_loss(x_batch, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        _log.info(f"🧠 Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")

    # Save all components
    torch.save(encoder.state_dict(), config["encoder"]["path"])
    # torch.save(world_model.state_dict(), config["world_model"]["path"])
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            wm_path = os.path.join(config["world_model"]["path"], f"{symbol}_{interval}_world_model.pth")
            torch.save(world_model.state_dict(), wm_path)
    torch.save(policy.state_dict(), config["ppo"]["policy_path"])
    torch.save(value_net.state_dict(), config["ppo"]["value_path"])

    _log.success("✅ Joint training complete and all components saved!")

# === Entry Point ===
if __name__ == "__main__":
    train_joint_model()

