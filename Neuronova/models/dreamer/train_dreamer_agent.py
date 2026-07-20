# === train_dreamer_agent.py ===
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
from models.dreamer.dreamer_ppo import DreamerPPOPolicy, DreamerValueNet
from utils.logger import logger as _log
from models.dreamer.reward_shaper import RewardShaper

# === Load Config ===
CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# === Load Best Reward Config ===
REWARD_CONFIG_PATH = os.path.join(ROOT, "config", "best_reward_config.yaml")
if os.path.exists(REWARD_CONFIG_PATH):
    with open(REWARD_CONFIG_PATH, "r") as f:
        reward_config = yaml.safe_load(f)
else:
    _log.warning("⚠️ best_reward_config.yaml not found. Using default reward weights.")
    reward_config = {}

# === Hyperparameters ===
LATENT_DIM = 128  # 128D Alignment (D-02)
HIDDEN_DIM = 128
EPOCHS = config["ppo"].get("epochs", 40)
BATCH_SIZE = config["ppo"].get("batch_size", 512)
LR = config["ppo"].get("lr", 3e-4)
CLIP_RATIO = config["ppo"].get("clip_ratio", 0.18)
GAMMA = config["ppo"].get("gamma", 0.995)
GAE_LAMBDA = config["ppo"].get("gae_lambda", 0.97)
ENTROPY_COEF = config["ppo"].get("entropy_coef", 0.006)
VALUE_COEF = config["ppo"].get("value_coef", 0.6)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_offline_ppo():
    _log.info(f"🎯 Training Dreamer RL Offline PPO Policy on {DEVICE}")

    # Load symbol timeframes
    symbol_timeframes = config.get("data", {}).get("symbol_timeframes", {})
    if not symbol_timeframes:
        raise KeyError("❌ Missing 'symbol_timeframes' or 'data.symbol_timeframes' in config.")

    # Paths
    paths = config.get("paths", {})
    policy_save_path = "Neuronova/models/trained/Assets/Global/Reinforcement Learning/dreamer_ppo/dreamer_ppo_policy.pth"
    value_save_path = "Neuronova/models/trained/Assets/Global/Reinforcement Learning/dreamer_ppo/dreamer_ppo_value.pth"
    
    os.makedirs(os.path.dirname(policy_save_path), exist_ok=True)

    # Initialize policy and value network
    policy = DreamerPPOPolicy(obs_dim=LATENT_DIM, action_dim=3, hidden_dim=128).to(DEVICE)
    value_net = DreamerValueNet(obs_dim=LATENT_DIM, hidden_dim=128).to(DEVICE)

    optimizer_policy = torch.optim.Adam(policy.parameters(), lr=LR)
    optimizer_value = torch.optim.Adam(value_net.parameters(), lr=LR)

    # Prepare complete offline transitions dataset
    env_data = []

    # Process each symbol & timeframe to build the offline transitions cache
    for symbol, timeframes in symbol_timeframes.items():
        for tf in timeframes:
            # 1. Load trained world model to decode transitions for reward shaping
            wm_path = os.path.join(ROOT, "models", "trained", "Assets", symbol, tf, "Reinforcement Learning", "world_model", f"{symbol}_{tf}_world_model.pth")
            if not os.path.exists(wm_path):
                _log.warning(f"⚠️ Missing world model checkpoint: {wm_path}. Skipping {symbol}-{tf}.")
                continue

            USE_SSL_ENCODER = config.get("encoder", {}).get("use_ssl_encoder", False)
            ENCODED_DIM = config.get("encoder", {}).get("output_dim", 128)
            world_model = WorldModel(input_dim=ENCODED_DIM if USE_SSL_ENCODER else LATENT_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
            try:
                world_model.load_state_dict(torch.load(wm_path, map_location=DEVICE))
                world_model.eval()
                _log.info(f"🌍 Loaded World Model for {symbol}-{tf} from {wm_path}")
            except Exception as e:
                _log.error(f"❌ Failed to load world model: {e}")
                continue

            # Load Reward Shaper
            shaper_config = config.get("reward_shaper", {})
            reward_shaper = RewardShaper(shaper_config, reward_config, symbol=symbol)

            # 2. Ingest cached imagined latents NPY/CSV
            npy_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.npy")
            csv_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.csv")
            if os.path.exists(npy_path):
                arr = np.load(npy_path).astype(np.float32)
            elif os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                arr = df.values.astype(np.float32)
            else:
                _log.warning(f"⚠️ Missing imagined latents file: {npy_path}. Skipping {symbol}-{tf}.")
                continue

            # Remove confidence column if present
            if arr.shape[1] == 129:
                arr = arr[:, :-1]
            
            _log.info(f"Loaded imagined transitions: shape {arr.shape} for {symbol}-{tf}")
            
            # Batch process features through decoder to compute prices
            latents_t = torch.tensor(arr[:-1], dtype=torch.float32, device=DEVICE)
            latents_tp1 = torch.tensor(arr[1:], dtype=torch.float32, device=DEVICE)

            with torch.no_grad():
                decoded_t = world_model.decode(latents_t)
                decoded_tp1 = world_model.decode(latents_tp1)
                decoded_pairs = torch.stack([decoded_t[:, 0], decoded_tp1[:, 0]], dim=1)

            env_data.append({
                'latents_t': latents_t,
                'latents_tp1': latents_tp1,
                'decoded_pairs': decoded_pairs,
                'shaper': reward_shaper
            })

    if not env_data:
        _log.error("❌ No offline transition data loaded. Cannot train PPO.")
        return

    # 3. PPO Training Loop
    OUTER_ITERATIONS = max(1, EPOCHS // 4)
    PPO_EPOCHS = 4
    
    for outer in range(OUTER_ITERATIONS):
        states_list = []
        next_states_list = []
        actions_list = []
        rewards_list = []
        old_log_probs_list = []

        for data in env_data:
            latents_t = data['latents_t']
            latents_tp1 = data['latents_tp1']
            decoded_pairs = data['decoded_pairs']
            shaper = data['shaper']
            
            with torch.no_grad():
                logits = policy(latents_t)
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
                old_log_probs = dist.log_prob(actions)
                
                rewards = shaper.shape(
                    latent=latents_t,
                    action_logits=logits,
                    next_latent=latents_tp1,
                    decoded=decoded_pairs
                )
            
            states_list.append(latents_t.cpu())
            next_states_list.append(latents_tp1.cpu())
            actions_list.append(actions.cpu())
            rewards_list.append(rewards.cpu())
            old_log_probs_list.append(old_log_probs.cpu())
            
        states_tensor = torch.cat(states_list, dim=0)
        next_states_tensor = torch.cat(next_states_list, dim=0)
        actions_tensor = torch.cat(actions_list, dim=0)
        rewards_tensor = torch.cat(rewards_list, dim=0)
        old_log_probs_tensor = torch.cat(old_log_probs_list, dim=0)

        dataset = torch.utils.data.TensorDataset(states_tensor, next_states_tensor, actions_tensor, rewards_tensor, old_log_probs_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        for epoch in range(PPO_EPOCHS):
            policy.train()
            value_net.train()
            
            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0

            for batch_states, batch_next_states, batch_actions, batch_rewards, batch_old_log_probs in loader:
                batch_states = batch_states.to(DEVICE)
                batch_next_states = batch_next_states.to(DEVICE)
                batch_actions = batch_actions.to(DEVICE)
                batch_rewards = batch_rewards.to(DEVICE)
                batch_old_log_probs = batch_old_log_probs.to(DEVICE)

                with torch.no_grad():
                    values = value_net(batch_states)
                    next_values = value_net(batch_next_states)
                    targets = batch_rewards + GAMMA * next_values
                    advantages = targets - values
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                logits = policy(batch_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * advantages

                policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy.mean()
                value_loss = VALUE_COEF * F.mse_loss(value_net(batch_states), targets)

                optimizer_policy.zero_grad()
                policy_loss.backward()
                optimizer_policy.step()

                optimizer_value.zero_grad()
                value_loss.backward()
                optimizer_value.step()

                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()

            _log.info(f"🏋️ Iter {outer+1}/{OUTER_ITERATIONS} | Epoch {epoch+1}/{PPO_EPOCHS} | Pol Loss: {epoch_policy_loss:.4f} | Val Loss: {epoch_value_loss:.4f}")

    # 4. Save Trained Policy Weights
    torch.save(policy.state_dict(), policy_save_path)
    torch.save(value_net.state_dict(), value_save_path)
    _log.success(f"💾 Trained PPO Policy successfully saved to {policy_save_path}")
    _log.success(f"💾 Trained PPO Value successfully saved to {value_save_path}")

    # 5. Generate and Export OOF Soft Predictions for Meta-King Ingestion
    policy.eval()
    
    USE_SSL_ENCODER = config.get("encoder", {}).get("use_ssl_encoder", False)
    RAW_INPUT_DIM = config.get("encoder", {}).get("input_dim", 232)
    ENCODED_DIM = config.get("encoder", {}).get("output_dim", 128)
    ENCODER_BASE_PATH = os.path.join(ROOT, "models", "trained", "ssl")

    try:
        from models.ssl_encoder import load_ssl_encoder
    except ImportError:
        load_ssl_encoder = None

    for symbol, timeframes in symbol_timeframes.items():
        for tf in timeframes:
            try:
                labeled_path = os.path.join(ROOT, "data", symbol, tf, "labeled_elite.parquet")
                if not os.path.exists(labeled_path):
                    _log.warning(f"⚠️ Missing labeled_elite.parquet for {symbol}-{tf} soft pred generation.")
                    continue

                df_labeled = pd.read_parquet(labeled_path)
                df_clean = df_labeled.replace([np.inf, -np.inf], np.nan).dropna()
                aligned_timestamps = df_clean["timestamp"].values if "timestamp" in df_clean.columns else df_clean.index.values

                df_features = df_clean.select_dtypes(include=[np.number])
                current_dim = df_features.shape[1]
                if current_dim > RAW_INPUT_DIM:
                    df_features = df_features.iloc[:, :RAW_INPUT_DIM]
                elif current_dim < RAW_INPUT_DIM:
                    for i in range(RAW_INPUT_DIM - current_dim):
                        df_features[f"_pad_{i}"] = 0.0

                obs_data = df_features.values.astype(np.float32)

                # Load SSL Encoder if needed
                encoder = None
                if USE_SSL_ENCODER and load_ssl_encoder is not None:
                    encoder_path = os.path.join(ENCODER_BASE_PATH, f"{symbol}_{tf}_encoder.pth")
                    if os.path.exists(encoder_path):
                        encoder = load_ssl_encoder(
                            encoder_path,
                            input_dim=RAW_INPUT_DIM,
                            model_dim=config["encoder"]["model_dim"],
                            nhead=config["encoder"]["nhead"],
                            num_layers=config["encoder"]["num_layers"],
                            latent_dim=ENCODED_DIM,
                            device=DEVICE
                        )
                        chk_input_dim = encoder.input_proj.in_features
                        if obs_data.shape[1] > chk_input_dim:
                            obs_data = obs_data[:, :chk_input_dim]
                        elif obs_data.shape[1] < chk_input_dim:
                            padding = np.zeros((obs_data.shape[0], chk_input_dim - obs_data.shape[1]), dtype=obs_data.dtype)
                            obs_data = np.concatenate([obs_data, padding], axis=1)

                # Load World Model
                wm_path = os.path.join(ROOT, "models", "trained", "Assets", symbol, tf, "Reinforcement Learning", "world_model", f"{symbol}_{tf}_world_model.pth")
                if not os.path.exists(wm_path):
                    _log.warning(f"⚠️ World Model missing: {wm_path}. Skipping OOF.")
                    continue
                    
                world_model = WorldModel(input_dim=ENCODED_DIM if USE_SSL_ENCODER else LATENT_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
                world_model.load_state_dict(torch.load(wm_path, map_location=DEVICE))
                world_model.eval()

                # Process in batches
                batch_size = 4096
                all_probs = []

                for i in range(0, len(obs_data), batch_size):
                    batch_obs = torch.tensor(obs_data[i:i+batch_size], dtype=torch.float32).to(DEVICE)
                    if USE_SSL_ENCODER and encoder is not None:
                        batch_obs = batch_obs.unsqueeze(1)
                        with torch.no_grad():
                            batch_encoded = encoder(batch_obs).squeeze(1)
                    else:
                        batch_encoded = batch_obs

                    with torch.no_grad():
                        latent = world_model.encode(batch_encoded)
                        if isinstance(latent, tuple): latent = latent[0]
                        logits = policy(latent)
                        probs = torch.softmax(logits, dim=-1).cpu().numpy()
                        all_probs.append(probs)

                probs = np.concatenate(all_probs, axis=0)

                df_preds = pd.DataFrame({
                    "timestamp": aligned_timestamps,
                    "prob_down": probs[:, 0], # 0 = SELL
                    "prob_neutral": probs[:, 1], # 1 = HOLD
                    "prob_up": probs[:, 2], # 2 = BUY
                    "model": "dreamer"
                })
                df_preds["timestamp"] = pd.to_datetime(df_preds["timestamp"])

                out_dir = os.path.join(ROOT, "data", "processed", symbol, tf, "soft_preds")
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, "dreamer_oof.parquet")
                df_preds.to_parquet(out_file, index=False)
                _log.success(f"✅ Generated Full Dreamer OOF soft-predictions for {symbol}-{tf} to {out_file} ({len(df_preds)} rows)")

            except Exception as e:
                _log.error(f"❌ Failed to generate soft preds for {symbol}-{tf}: {e}")

if __name__ == "__main__":
    train_offline_ppo()
