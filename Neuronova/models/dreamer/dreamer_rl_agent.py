import os
import sys
import yaml
import json
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from tqdm import tqdm

ACTION_MEANING = {0: "SELL", 1: "HOLD", 2: "BUY"}

# Dynamically route to Veyronyx root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)

ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.agi_adaptation.world_model import WorldModel
from models.ssl_encoder import SSLTransformerEncoder, FusionEncoder
from models.dreamer.dreamer_ppo import DreamerPPOPolicy, DreamerValueNet
from utils.logger import logger as _log
from models.dreamer.reward_shaper import RewardShaper
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv


def safe_json(val):
    if isinstance(val, (np.floating, np.integer)):
        return val.item()  # Convert to native Python float or int
    return val


def normalize_obs(obs_tensor, method="clamp"):
    if method == "clamp":
        return torch.clamp(obs_tensor, -3.0, 3.0)
    elif method == "scale":
        return (obs_tensor - obs_tensor.mean()) / (obs_tensor.std() + 1e-6)
    else:
        return obs_tensor


def load_df_dict(symbol_timeframes, base_path="Neuronova/data"):
    df_dict = {}
    for symbol, timeframes in symbol_timeframes.items():
        df_dict[symbol] = {}
        for tf in timeframes:
            parquet_path = os.path.join(base_path, f"{symbol}/{tf}/indicators_mtf.parquet")
            csv_path = os.path.join(base_path, f"{symbol}/{tf}/indicators_mtf.csv")
            if os.path.exists(parquet_path):
                df = pd.read_parquet(parquet_path)
            elif os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
            else:
                raise FileNotFoundError(f"❌ Missing data file: {parquet_path} or {csv_path}")

            # Convert key price columns safely to float
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)

            # Drop non-numeric columns except for required ones like 'close'
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            required_cols = ['close']  # Add more if needed
            final_cols = list(set(numeric_cols + required_cols))
            df = df[final_cols]

            # Final check
            if 'close' not in df.columns:
                raise ValueError(f"❌ 'close' column missing after processing for {symbol}-{tf}")

            df_dict[symbol][tf] = df.astype(np.float32)

    return df_dict


def train_dreamer_ppo(agent_path: str, config: dict, agent_id=None, optuna_mode=False):
    torch.autograd.set_detect_anomaly(True)
    _log.info(f"🎯 Training Dreamer PPO for agent: {agent_id or agent_path}")

    if not config:
        raise ValueError("❌ Missing config dict — cannot train agent.")

    paths = config.get("paths", {})
    policy_path = paths.get("ppo_policy")
    value_path = paths.get("ppo_value")
    if not policy_path or not value_path:
        if optuna_mode:
            _log.warning("⚠️ Optuna mode: policy/value paths missing — skipping saving.")
            policy_path, value_path = None, None
        else:
            raise ValueError("❌ Agent-specific PPO policy/value paths missing in config['paths'].")

    symbol_timeframes = config.get("symbol_timeframes", config.get("data", {}).get("symbol_timeframes"))
    if not symbol_timeframes:
        raise KeyError("❌ Missing 'symbol_timeframes' in config.")

    # Load imagined latent data per symbol/timeframe
    imagined_paths = paths.get("imagined_data_per_symbol")
    if not imagined_paths or not isinstance(imagined_paths, dict):
        if optuna_mode:
            _log.warning("⚠️ Optuna mode: Missing or invalid imagined data. Skipping.")
            return {"mean_reward": -999}
        raise ValueError("❌ Missing or invalid 'imagined_data_per_symbol' in config['paths'].")

    # Load all imagined latents into dict per symbol and timeframe (as done before)
    imagined_data = {}
    for sym, tf_map in imagined_paths.items():
        imagined_data[sym] = {}
        if isinstance(tf_map, dict):
            for tf, path in tf_map.items():
                if not os.path.exists(path):
                    _log.warning(f"Imagined latent file missing: {path}. Skipping...")
                    continue
                df = pd.read_csv(path)
                arr = df.values.astype(np.float32)
                if arr.shape[1] == 23:
                    arr = arr[:, :-1]  # Remove confidence col if present
                imagined_data[sym][tf] = arr
                _log.info(f"Loaded imagined latents for {sym} {tf}: shape {arr.shape}")
        else:
            raise ValueError(f"Imagined data paths malformed for {sym}")

    # Load real data (fully loaded dict of dataframes)
    real_data = load_df_dict(symbol_timeframes)

    # Initialize the env with both real and imagined data
    env = MultiTFMultiSymbolEnv(
        df_dict=real_data,
        imagined_data=imagined_data,
        fusion_mode=True,
        use_encoder=False,  # We apply fusionencoder explicitly after env output
        device=config.get("device", "cpu"),
        obs_len=32,
        reward_shaping=True,
        bypass_ppo=False,
        max_steps=5000,
    )

    total_input_dim = env.observation_space.shape[0]
    _log.info(f"Fusion Encoder input dim: {total_input_dim}")
    

    # Create and load pretrained FusionEncoder
    fusion_encoder = FusionEncoder(input_dim=total_input_dim, output_dim=22).to(env.device)
    fusion_path = "Neuronova/models/trained/Assets/Global/Predictive Models/fusion_encoder/fusion_encoder_weights.pth"
    if not os.path.exists(fusion_path):
        fusion_path = "Neuronova/models/trained/fusion_encoder_weights.pth"
    if os.path.exists(fusion_path):
        fusion_encoder.load_state_dict(torch.load(fusion_path, map_location=env.device))
        _log.info("Loaded pretrained Fusion Encoder weights")
    else:
        _log.warning(f"Fusion Encoder weights not found at {fusion_path}. Initializing with random weights.")
    fusion_encoder.eval()

    # Initialize policy and value network (latent dim = 22)
    policy = DreamerPPOPolicy(obs_dim=22, action_dim=5).to(env.device)
    value_net = DreamerValueNet(22).to(env.device)

    optimizer_policy = torch.optim.Adam(policy.parameters(), lr=config["ppo"].get("lr", 3e-4))
    optimizer_value = torch.optim.Adam(value_net.parameters(), lr=config["ppo"].get("lr", 3e-4))
    batch_size = config["ppo"].get("batch_size", 64)
    epochs = config["ppo"].get("epochs", 20)

    reward_shaper = RewardShaper(
        config.get("reward_shaper", {}), 
        yaml.safe_load(open("Neuronova/config/best_reward_config.yaml"))
    )

    best_reward, best_epoch = -float('inf'), -1

    import time
    start_time = time.time()
    max_duration_seconds = 600  # 10 minutes training time limit

    # Training Loop
    for epoch in range(epochs):
        if time.time() - start_time > max_duration_seconds:
            _log.warning("⏰ 10-minute training time limit reached! Forcefully ending epochs.")
            break

        obs, _ = env.reset()
        _log.info(f"ENV RESET OBS SHAPE: {obs.shape}")
        done = False
        cumulative_loss = 0
        step_count = 0
        
        optimizer_policy.zero_grad()
        optimizer_value.zero_grad()
        
        while not done:
            if time.time() - start_time > max_duration_seconds:
                _log.warning("⏰ 10-minute training time limit reached mid-epoch! Forcefully ending step loop.")
                break

            # obs shape should be: (1, total_input_dim)
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=env.device)
            with torch.no_grad():
                latent = fusion_encoder(obs_tensor)  # (1,22)

            latent = latent.detach()

            # PPO policy forward
            logits = policy(latent)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            # Step in environment
            if len(symbol_timeframes) == 1:
                next_obs, reward, done, _, _ = env.step(action.item())
            else:
                next_obs, reward, done, _, _ = env.step({s: action.item() for s in env.symbols})

            reward = torch.tensor(reward, dtype=torch.float32, device=env.device)

            # Compute policy loss using shaped environment reward
            shaped_reward = torch.tensor(reward_shaper(reward.item()), dtype=torch.float32, device=env.device)
            scaled_reward = shaped_reward * 0.01  # example scale
            advantage = scaled_reward - value_net(latent).squeeze(-1).detach()

            ratio = (log_prob - log_prob.detach()).exp()  # Simplified as example
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
            
            entropy = dist.entropy().mean()
            entropy_coef = 0.01
            policy_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy

            value_loss = F.mse_loss(value_net(latent).squeeze(-1), scaled_reward)

            # Backprop and optimize with gradient accumulation
            (policy_loss / batch_size).backward()
            (value_loss / batch_size).backward()

            step_count += 1
            if step_count % batch_size == 0 or done:
                # Add gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(value_net.parameters(), max_norm=0.5)
                
                optimizer_policy.step()
                optimizer_value.step()
                
                optimizer_policy.zero_grad()
                optimizer_value.zero_grad()

            obs = next_obs

            cumulative_loss += policy_loss.item()

        _log.info(f"Epoch {epoch+1}/{epochs} Policy Loss: {cumulative_loss:.5f}")

        # Track best reward if applicable
        if cumulative_loss < best_reward:  # or track appropriate metric
            best_reward = cumulative_loss
            best_epoch = epoch

    _log.success(f"Training complete, best reward {best_reward} at epoch {best_epoch}")

    # Save weights
    if not optuna_mode and policy_path and value_path:
        torch.save(policy.state_dict(), policy_path)
        torch.save(value_net.state_dict(), value_path)
        _log.info("Saved policy and value network weights.")

    # Run evaluation loop as needed...

    return best_reward

# Usage:
if __name__ == '__main__':
    config_path = os.path.join("Neuronova", "config", "dreamer_config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found at {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    mean_reward = train_dreamer_ppo(agent_path="DreamerRLAgent", config=config)
    print(f"Training completed with mean reward {mean_reward}")





