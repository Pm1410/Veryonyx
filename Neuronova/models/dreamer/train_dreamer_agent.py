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
    policy_save_path = paths.get("ppo_policy", "Neuronova/models/trained/dreamer_ppo_policy.pth")
    value_save_path = paths.get("ppo_value", "Neuronova/models/trained/dreamer_ppo_value.pth")
    
    os.makedirs(os.path.dirname(policy_save_path), exist_ok=True)

    # Initialize policy and value network
    policy = DreamerPPOPolicy(obs_dim=LATENT_DIM, action_dim=3, hidden_dim=128).to(DEVICE)
    value_net = DreamerValueNet(obs_dim=LATENT_DIM, hidden_dim=128).to(DEVICE)

    optimizer_policy = torch.optim.Adam(policy.parameters(), lr=LR)
    optimizer_value = torch.optim.Adam(value_net.parameters(), lr=LR)

    # Prepare complete offline transitions dataset
    states_list = []
    next_states_list = []
    actions_list = []
    rewards_list = []

    # Process each symbol & timeframe to build the offline transitions cache
    for symbol, timeframes in symbol_timeframes.items():
        for tf in timeframes:
            # 1. Load trained world model to decode transitions for reward shaping
            wm_path = os.path.join(ROOT, config["world_model"].get("path", ""), f"{symbol}_{tf}_world_model.pth")
            if not os.path.exists(wm_path):
                _log.warning(f"⚠️ Missing world model checkpoint: {wm_path}. Skipping {symbol}-{tf}.")
                continue

            world_model = WorldModel(input_dim=LATENT_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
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

            # 2. Ingest cached imagined latents CSV
            csv_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.csv")
            if not os.path.exists(csv_path):
                _log.warning(f"⚠️ Missing imagined latents file: {csv_path}. Skipping {symbol}-{tf}.")
                continue

            df = pd.read_csv(csv_path)
            # Remove confidence column if present
            arr = df.values.astype(np.float32)
            if arr.shape[1] == 129:
                arr = arr[:, :-1]
            
            _log.info(f"Loaded imagined transitions: shape {arr.shape} for {symbol}-{tf}")
            
            # Construct offline transition sequences
            # Since trajectories are rolling rollouts of size 10, we can construct transitions:
            # state = arr[t], next_state = arr[t+1]
            # action = cached behavior or policy action
            num_transitions = len(arr) - 1
            
            # Batch process features through decoder to compute prices
            latents_t = torch.tensor(arr[:-1], dtype=torch.float32, device=DEVICE)
            latents_tp1 = torch.tensor(arr[1:], dtype=torch.float32, device=DEVICE)

            with torch.no_grad():
                decoded_t = world_model.decode(latents_t)
                decoded_tp1 = world_model.decode(latents_tp1)
                # decoded_pair[:, 0] = close price of t, decoded_pair[:, 1] = close price of t+1
                decoded_pairs = torch.stack([decoded_t[:, 0], decoded_tp1[:, 0]], dim=1)

            # Build transition data
            states_list.append(arr[:-1])
            next_states_list.append(arr[1:])
            
            # Action sampling for initial dataset population
            with torch.no_grad():
                actions, _, _ = policy.sample_action(latents_t)
                # Shape rewards
                rewards = reward_shaper.shape(
                    latent=latents_t,
                    action_logits=policy(latents_t),
                    next_latent=latents_tp1,
                    decoded=decoded_pairs
                )
            
            actions_list.append(actions.cpu().numpy())
            rewards_list.append(rewards.cpu().numpy())

    if not states_list:
        _log.error("❌ No offline transition data loaded. Cannot train PPO.")
        return

    # Concatenate all datasets
    states_all = np.concatenate(states_list, axis=0)
    next_states_all = np.concatenate(next_states_list, axis=0)
    actions_all = np.concatenate(actions_list, axis=0)
    rewards_all = np.concatenate(rewards_list, axis=0)

    _log.info(f"🚀 Total offline training samples assembled: {states_all.shape[0]}")

    # Convert to PyTorch Tensors
    states_tensor = torch.tensor(states_all, dtype=torch.float32)
    next_states_tensor = torch.tensor(next_states_all, dtype=torch.float32)
    actions_tensor = torch.tensor(actions_all, dtype=torch.long)
    rewards_tensor = torch.tensor(rewards_all, dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(states_tensor, next_states_tensor, actions_tensor, rewards_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3. Offline PPO Training Loop
    for epoch in range(EPOCHS):
        policy.train()
        value_net.train()
        
        epoch_policy_loss = 0.0
        epoch_value_loss = 0.0

        for batch_states, batch_next_states, batch_actions, batch_rewards in loader:
            batch_states = batch_states.to(DEVICE)
            batch_next_states = batch_next_states.to(DEVICE)
            batch_actions = batch_actions.to(DEVICE)
            batch_rewards = batch_rewards.to(DEVICE)

            # Compute Value Targets & Advantages
            with torch.no_grad():
                values = value_net(batch_states)
                next_values = value_net(batch_next_states)
                # Temporal Difference targets
                targets = batch_rewards + GAMMA * next_values
                advantages = targets - values
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Evaluate actions under the current policy
            logits = policy(batch_states)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(batch_actions)
            entropy = dist.entropy()

            # For offline learning, since we don't have old log_probs stored, we can use 
            # log probability ratio of the current gradient update iteration
            ratio = torch.exp(new_log_probs - new_log_probs.detach())
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * advantages

            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy.mean()
            value_loss = VALUE_COEF * F.mse_loss(value_net(batch_states), targets)

            # Backpropagation
            optimizer_policy.zero_grad()
            policy_loss.backward()
            optimizer_policy.step()

            optimizer_value.zero_grad()
            value_loss.backward()
            optimizer_value.step()

            epoch_policy_loss += policy_loss.item()
            epoch_value_loss += value_loss.item()

        _log.info(f"🏋️ Epoch {epoch+1:02d}/{EPOCHS:02d} | Policy Loss: {epoch_policy_loss:.4f} | Value Loss: {epoch_value_loss:.4f}")

    # 4. Save Trained Policy Weights
    torch.save(policy.state_dict(), policy_save_path)
    torch.save(value_net.state_dict(), value_save_path)
    _log.success(f"💾 Trained PPO Policy successfully saved to {policy_save_path}")
    _log.success(f"💾 Trained PPO Value successfully saved to {value_save_path}")

    # 5. Generate and Export OOF Soft Predictions for Meta-King Ingestion
    policy.eval()
    for symbol, timeframes in symbol_timeframes.items():
        for tf in timeframes:
            try:
                csv_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.csv")
                labeled_path = os.path.join(ROOT, "data", symbol, tf, "labeled.parquet")
                if not os.path.exists(csv_path) or not os.path.exists(labeled_path):
                    _log.warning(f"⚠️ Missing files for {symbol}-{tf} soft pred generation.")
                    continue

                df_latents = pd.read_csv(csv_path)
                df_labeled = pd.read_parquet(labeled_path)

                # Strip confidence if present
                arr_latents = df_latents.values.astype(np.float32)
                if arr_latents.shape[1] == 129:
                    arr_latents = arr_latents[:, :-1]

                num_samples = min(len(arr_latents), len(df_labeled))
                arr_latents = arr_latents[:num_samples]
                
                # Fetch timestamps from labeled data
                if "timestamp" in df_labeled.columns:
                    timestamps = df_labeled.iloc[:num_samples]["timestamp"].values
                else:
                    timestamps = df_labeled.index[:num_samples].values

                # Inference through policy
                latents_tensor = torch.tensor(arr_latents, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    logits = policy(latents_tensor)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()

                # Action mapping: 0 -> prob_up, 1 -> prob_down, 2 -> prob_neutral
                df_preds = pd.DataFrame({
                    "timestamp": timestamps,
                    "prob_down": probs[:, 1],
                    "prob_neutral": probs[:, 2],
                    "prob_up": probs[:, 0],
                    "model": "dreamer"
                })
                df_preds["timestamp"] = pd.to_datetime(df_preds["timestamp"])

                out_dir = os.path.join(ROOT, "data", "processed", symbol, tf, "soft_preds")
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, "dreamer_oof.csv")
                df_preds.to_csv(out_file, index=False)
                _log.success(f"✅ Generated Dreamer OOF soft-predictions for {symbol}-{tf} to {out_file}")

            except Exception as e:
                _log.error(f"❌ Failed to generate soft preds for {symbol}-{tf}: {e}")

if __name__ == "__main__":
    train_offline_ppo()
