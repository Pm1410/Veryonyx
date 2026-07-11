# === simulate_imagination.py ===
import os
import sys
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm

# === Path Setup ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../../.."))
os.chdir(PROJECT_ROOT)
ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

# === Imports ===
from models.agi_adaptation.world_model import WorldModel
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from models.ssl_encoder import load_ssl_encoder
from utils.io_utils import load_csv_data, save_csv_data
from utils.logger import logger as _log

# === Load Config ===
CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# === Constants & Hyperparams ===
USE_SSL_ENCODER = config.get("encoder", {}).get("use_ssl_encoder", False)
RAW_INPUT_DIM = config.get("encoder", {}).get("input_dim", 232)
ENCODED_DIM = config.get("encoder", {}).get("output_dim", 128)
LATENT_DIM = 128  # Scaled up to 128D representation alignment (D-02)
HIDDEN_DIM = 128  # Scaled up to 128D representation alignment (D-02)
IMAGINE_HORIZON = config.get("imagination", {}).get("horizon", 10)
ROLLS_PER_SYMBOL = config.get("imagination", {}).get("rollouts_per_symbol", 128)
SYMBOLS = config.get("ppo", {}).get("symbols", ["BTCUSDT"])
DEFAULT_TIMEFRAME = "15m"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Paths ===
ENCODER_BASE_PATH = os.path.join(ROOT, "models", "trained", "ssl")
WORLD_MODEL_DIR = os.path.join(ROOT, "models", "trained", "Assets")
PPO_POLICY_PATH = os.path.join(ROOT, config["ppo"].get("policy_path", ""))
REAL_CSV_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "data")

# === Determine PPO input size ===
ppo_input_dim = LATENT_DIM  # Always use world model latent as PPO input
ppo_action_dim = 3 if config.get("ppo", {}).get("discrete_actions", True) else 1

# === Load/Create PPO Policy ===
ppo_policy = DreamerPPOPolicy(obs_dim=ppo_input_dim, action_dim=ppo_action_dim, hidden_dim=128).to(DEVICE)

if PPO_POLICY_PATH and os.path.exists(PPO_POLICY_PATH):
    try:
        raw_state = torch.load(PPO_POLICY_PATH, map_location=DEVICE)
        try:
            ppo_policy.load_state_dict(raw_state)
            _log.success("✅ PPO policy loaded successfully.")
        except RuntimeError:
            _log.warning("⚠️ PPO policy mismatch. Attempting key remap...")
            remapped = {k.replace("policy_net", "net"): v for k, v in raw_state.items()}
            ppo_policy.load_state_dict(remapped)
            _log.success("✅ PPO policy loaded after key remap.")
    except Exception as e:
        _log.warning(f"⚠️ Failed to load PPO policy: {e}. Proceeding with new policy.")
else:
    _log.warning(f"⚠️ PPO policy not found at: {PPO_POLICY_PATH}. Proceeding with untrained PPO policy.")

ppo_policy.eval()
_log.info("🤖 PPO policy ready.")

# === Imagination Function ===
def generate_imagined_data(symbol: str, timeframe: str):
    input_csv = os.path.join(REAL_CSV_DIR, symbol, timeframe, "indicators_mtf.csv")
    input_parquet = os.path.join(REAL_CSV_DIR, symbol, timeframe, "indicators_mtf.parquet")
    output_parquet = os.path.join(OUTPUT_DIR, symbol, timeframe, "imagined_pnl.parquet")
    os.makedirs(os.path.dirname(output_parquet), exist_ok=True)

    if os.path.exists(input_parquet):
        df = pd.read_parquet(input_parquet)
    elif os.path.exists(input_csv):
        df = load_csv_data(input_csv)
    else:
        _log.error(f"❌ Missing input file: {input_csv} or {input_parquet}")
        return

    # Keep timestamp for merging later
    timestamps = df['timestamp'].values if 'timestamp' in df.columns else df.index.values if isinstance(df.index, pd.DatetimeIndex) else None
    
    df_features = df.select_dtypes(include=[np.number]).dropna()
    
    # Adjust dimensions
    current_dim = df_features.shape[1]
    if current_dim > RAW_INPUT_DIM:
        _log.warning(f"⚠️ Trimming input features from {current_dim} to {RAW_INPUT_DIM}")
        df_features = df_features.iloc[:, :RAW_INPUT_DIM]
    elif current_dim < RAW_INPUT_DIM:
        _log.warning(f"⚠️ Padding input features from {current_dim} to {RAW_INPUT_DIM}")
        for i in range(RAW_INPUT_DIM - current_dim):
            df_features[f"_pad_{i}"] = 0.0

    # Process ALL rows for the RL pipeline to have full context
    obs_data = df_features.values.astype(np.float32)
    if timestamps is not None:
        timestamps = timestamps[-len(obs_data):]

    # === Load SSL Encoder ===
    encoder = None
    if USE_SSL_ENCODER:
        encoder_path = os.path.join(ENCODER_BASE_PATH, f"{symbol}_{timeframe}_encoder.pth")
        if not os.path.exists(encoder_path):
            _log.error(f"❌ SSL Encoder checkpoint not found: {encoder_path}")
            return
        try:
            encoder = load_ssl_encoder(
                encoder_path,
                input_dim=RAW_INPUT_DIM,
                model_dim=config["encoder"]["model_dim"],
                nhead=config["encoder"]["nhead"],
                num_layers=config["encoder"]["num_layers"],
                latent_dim=ENCODED_DIM,
                device=DEVICE
            )
            _log.info(f"🔗 SSL Encoder loaded: {encoder_path}")
            
            chk_input_dim = encoder.input_proj.in_features
            if obs_data.shape[1] > chk_input_dim:
                obs_data = obs_data[:, :chk_input_dim]
            elif obs_data.shape[1] < chk_input_dim:
                padding = np.zeros((obs_data.shape[0], chk_input_dim - obs_data.shape[1]), dtype=obs_data.dtype)
                obs_data = np.concatenate([obs_data, padding], axis=1)
        except Exception as e:
            _log.error(f"❌ Failed to load SSL Encoder: {e}")
            return

    # === Load World Model ===
    wm_path = os.path.join(WORLD_MODEL_DIR, symbol, timeframe, "Reinforcement Learning", "world_model", f"{symbol}_{timeframe}_world_model.pth")
    if not os.path.exists(wm_path):
        _log.error(f"❌ World Model missing: {wm_path}")
        return

    world_model = WorldModel(input_dim=ENCODED_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
    world_model.load_state_dict(torch.load(wm_path, map_location=DEVICE))
    world_model.eval()
    _log.info(f"🌍 Loaded World Model for {symbol}-{timeframe}")

    # === Latent Rollouts (Batched for speed) ===
    imagined_data = []
    all_latents = []
    batch_size = 512
    
    for i in tqdm(range(0, len(obs_data), batch_size), desc=f"🌌 Imagining {symbol}-{timeframe}", disable=not sys.stdout.isatty()):
        batch_obs = obs_data[i:i+batch_size]
        obs_tensor = torch.tensor(batch_obs, dtype=torch.float32).to(DEVICE)
        
        if USE_SSL_ENCODER:
            obs_tensor = obs_tensor.unsqueeze(1)
            with torch.no_grad():
                encoded = encoder(obs_tensor).squeeze(1)
        else:
            encoded = obs_tensor

        with torch.no_grad():
            latent = world_model.encode(encoded)
            if isinstance(latent, tuple): latent = latent[0]
            
        all_latents.append(latent.detach().cpu().numpy())

        # Track initial feature_0 (assumed to be price/return)
        with torch.no_grad():
            initial_decoded = world_model.decode(latent)
            if isinstance(initial_decoded, tuple): initial_decoded = initial_decoded[0]
            initial_price = initial_decoded[:, 0]

        for _ in range(IMAGINE_HORIZON):
            with torch.no_grad():
                latent_input = latent[0] if isinstance(latent, tuple) else latent
                action, _, confidence = ppo_policy.sample_action(latent_input)
                action_one_hot = F.one_hot(action.long(), num_classes=3).float()
                latent = world_model.transition(latent_input, action_one_hot)
                if isinstance(latent, tuple): latent = latent[0]
                
        # Final step decoded
        with torch.no_grad():
            final_decoded = world_model.decode(latent)
            if isinstance(final_decoded, tuple): final_decoded = final_decoded[0]
            final_price = final_decoded[:, 0]
            
        # PnL is the difference between final imagined state and initial state
        imagined_pnl_batch = (final_price - initial_price).detach().cpu().numpy()
        imagined_data.extend(imagined_pnl_batch)

    # Save to parquet with timestamps
    imagined_df = pd.DataFrame({"imagined_pnl": imagined_data})
    if timestamps is not None:
        imagined_df["timestamp"] = timestamps
    
    imagined_df.to_parquet(output_parquet, index=False)
    _log.success(f"✅ Imagined {symbol}-{timeframe} → {output_parquet}")

    # Save latents for PPO training
    latents_out = np.concatenate(all_latents, axis=0)
    latents_npy = os.path.join(OUTPUT_DIR, symbol, timeframe, "imagined_latents.npy")
    np.save(latents_npy, latents_out)
    _log.success(f"✅ Saved imagined latents → {latents_npy}")

# === CLI Entrypoint ===
if __name__ == "__main__":
    for symbol in SYMBOLS:
        sym, tf = (symbol["symbol"], symbol.get("timeframe", DEFAULT_TIMEFRAME)) if isinstance(symbol, dict) else (symbol, DEFAULT_TIMEFRAME)
        try:
            generate_imagined_data(sym, tf)
        except Exception as e:
            _log.error(f"❌ Imagination failed for {sym}-{tf}: {e}")
