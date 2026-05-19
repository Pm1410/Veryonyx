"""
👑 Neuronova Joint Execution System (PPO RL + Dreamer Actor)
============================================================
Simultaneously runs the trained PPO RL Execution Agent and the
Dreamer Actor on live market features, alignments their predictions,
and triggers risk-filtered joint trade executions.

Joint Consensus Rules:
  • LONG/BUY: Both models agree on BUY/LONG
  • SHORT/SELL: Both models agree on SELL/SHORT
  • HOLD/FLAT: Any disagreement or HOLD signal from either model
"""

import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../.."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))

# --- Imports ---
from utils.logger import logger as _log
from models.ssl_encoder import SSLTransformerEncoder
from models.agi_adaptation.world_model import WorldModel
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from stable_baselines3 import PPO
from execution.execute_trade import execute_trade as live_execute

# --- Load Configs ---
DREAMER_CONFIG_PATH = os.path.join(ROOT, "config", "dreamer_config.yaml")
with open(DREAMER_CONFIG_PATH, "r") as f:
    dreamer_config = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 128
HIDDEN_DIM = 128
RAW_INPUT_DIM = 232
ENCODED_DIM = 128

def load_dreamer_actor(symbol: str, timeframe: str):
    """Load the SSL Encoder, World Model, and Dreamer PPO policy for joint prediction."""
    # 1. Load SSL Encoder
    encoder_path = os.path.join(ROOT, "models", "trained", "ssl", f"{symbol}_{timeframe}_encoder.pth")
    if not os.path.exists(encoder_path):
        _log.error(f"❌ SSL Encoder not found at {encoder_path}")
        return None, None, None
    
    encoder = SSLTransformerEncoder(input_dim=RAW_INPUT_DIM, latent_dim=ENCODED_DIM).to(DEVICE)
    encoder.load_state_dict(torch.load(encoder_path, map_location=DEVICE, weights_only=True))
    encoder.eval()
    
    # 2. Load World Model
    wm_path = os.path.join(ROOT, "models", "trained", "world_model", f"{symbol}_{timeframe}_world_model.pth")
    if not os.path.exists(wm_path):
        # Fallback to general path
        wm_path = os.path.join(ROOT, "models", "trained", f"{symbol}_{timeframe}_world_model.pth")
        
    if not os.path.exists(wm_path):
        _log.error(f"❌ World Model not found at {wm_path}")
        return None, None, None
        
    world_model = WorldModel(input_dim=ENCODED_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
    world_model.load_state_dict(torch.load(wm_path, map_location=DEVICE, weights_only=True))
    world_model.eval()
    
    # 3. Load Dreamer PPO Policy (Actor)
    policy_path = os.path.join(ROOT, "models", "trained", "dreamer_ppo_policy.pth")
    if not os.path.exists(policy_path):
        _log.error(f"❌ Dreamer PPO policy not found at {policy_path}")
        return None, None, None
        
    policy = DreamerPPOPolicy(obs_dim=LATENT_DIM, action_dim=3, hidden_dim=128).to(DEVICE)
    policy.load_state_dict(torch.load(policy_path, map_location=DEVICE, weights_only=True))
    policy.eval()
    
    return encoder, world_model, policy

def load_rl_agent(symbol: str, timeframe: str):
    """Load the trained Stable-Baselines3 PPO RL agent."""
    model_path = os.path.join(ROOT, "models", "trained", "Global", "rl", f"{symbol}_{timeframe}_ppo.zip")
    if not os.path.exists(model_path):
        _log.error(f"❌ RL PPO model not found at {model_path}")
        return None
    
    model = PPO.load(model_path, device=DEVICE)
    return model

def get_joint_action(symbol: str, timeframe: str, live_features_path: str):
    """
    Executes a forward pass on both models to obtain joint action decisions.
    
    Args:
        symbol (str): e.g. 'ETHUSDT'
        timeframe (str): e.g. '15m'
        live_features_path (str): path to the live incoming feature parquet/CSV
    """
    _log.info(f"🔮 Executing joint inference for {symbol}-{timeframe} using live features...")
    
    # Load live features
    if live_features_path.endswith(".parquet"):
        df = pd.read_parquet(live_features_path)
    else:
        df = pd.read_csv(live_features_path)
        
    if df.empty:
        _log.error("❌ Live feature dataset is empty!")
        return None
        
    # Get last tick features
    df = df.select_dtypes(include=[np.number]).dropna()
    if df.empty:
        _log.error("❌ No valid numeric data found in live features!")
        return None
        
    last_row = df.iloc[-1]
    
    # --- 1. Dreamer Actor Action ---
    encoder, world_model, dreamer_policy = load_dreamer_actor(symbol, timeframe)
    if not encoder or not world_model or not dreamer_policy:
        _log.error("❌ Failed to load Dreamer Actor components!")
        return None
        
    # Prepare input sequence for SSL
    raw_vals = last_row.values[:RAW_INPUT_DIM].astype(np.float32)
    if len(raw_vals) < RAW_INPUT_DIM:
        raw_vals = np.pad(raw_vals, (0, RAW_INPUT_DIM - len(raw_vals)), 'constant')
        
    obs_tensor = torch.tensor(raw_vals, dtype=torch.float32).unsqueeze(0).unsqueeze(1).to(DEVICE) # [1, 1, 232]
    
    with torch.no_grad():
        encoded = encoder(obs_tensor).squeeze(1) # [1, 128]
        latent = world_model.encode(encoded)
        if isinstance(latent, tuple):
            latent = latent[0]
        logits = dreamer_policy(latent)
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        dreamer_action_idx = int(np.argmax(probs))
        
    # Mappings: 0 = SELL, 1 = HOLD, 2 = BUY
    dreamer_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
    dreamer_decision = dreamer_map.get(dreamer_action_idx, "HOLD")
    dreamer_conf = float(np.max(probs))
    
    # --- 2. RL Execution Executive Action ---
    rl_agent = load_rl_agent(symbol, timeframe)
    if not rl_agent:
        _log.error("❌ Failed to load RL PPO Agent!")
        return None
        
    # Build RL observation matching Env format (excluding target & non-features)
    drop_cols = ['timestamp', 'target_3class', 'target_binary', 'target', 'funding_rate', 'volume']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    rl_feats = last_row[feature_cols].values.astype(np.float32)
    # Append environment state mock: [current_position=0.0, unrealized_pnl=0.0, balance_pct=1.0]
    rl_obs = np.concatenate([rl_feats, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    
    action, _ = rl_agent.predict(rl_obs, deterministic=True)
    rl_action_val = float(action[0])
    
    # Mappings for Continuous Space: >0.3 = BUY, <-0.3 = SELL, else HOLD
    if rl_action_val > 0.3:
        rl_decision = "BUY"
    elif rl_action_val < -0.3:
        rl_decision = "SELL"
    else:
        rl_decision = "HOLD"
        
    # --- 3. Joint Consensus Resolution ---
    joint_decision = "HOLD"
    if dreamer_decision == "BUY" and rl_decision == "BUY":
        joint_decision = "BUY"
    elif dreamer_decision == "SELL" and rl_decision == "SELL":
        joint_decision = "SELL"
        
    _log.info(f"🤖 [RL Agent] Decision: {rl_decision} (raw action: {rl_action_val:.4f})")
    _log.info(f"🧠 [Dreamer Actor] Decision: {dreamer_decision} (confidence: {dreamer_conf:.2%})")
    _log.success(f"👑 [Joint Consensus Resolution] Action decreed: {joint_decision}!")
    
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "rl_decision": rl_decision,
        "dreamer_decision": dreamer_decision,
        "joint_decision": joint_decision,
        "dreamer_confidence": dreamer_conf,
        "rl_raw_value": rl_action_val
    }

def run_execution(symbol: str, timeframe: str):
    """Runs end-to-end execution flow."""
    live_features_path = os.path.join(ROOT, "data", symbol, timeframe, "labeled.parquet")
    if not os.path.exists(live_features_path):
        # Fallback to indicators_mtf
        live_features_path = os.path.join(ROOT, "data", symbol, timeframe, "indicators_mtf.parquet")
        
    if not os.path.exists(live_features_path):
        _log.error(f"❌ No live features parquet found at {live_features_path}!")
        return
        
    result = get_joint_action(symbol, timeframe, live_features_path)
    if not result:
        return
        
    # Map decision to execution signal
    if result["joint_decision"] != "HOLD":
        direction = "LONG" if result["joint_decision"] == "BUY" else "SHORT"
        
        signal = {
            "symbol": symbol,
            "direction": direction,
            "position_size": 0.1,  # Capped premium safe risk limit 10%
            "tp": 0.015,          # 1.5% TP
            "sl": 0.005,          # 0.5% SL
            "interval": timeframe
        }
        
        _log.info(f"🚀 Triggering order placement on exchange for {symbol} | Direction: {direction}")
        live_execute(signal)
    else:
        _log.info(f"⚖️ Standing flat. No orders executed for {symbol}.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Neuronova Joint Execution System")
    parser.add_argument("--symbol", type=str, default="ETHUSDT", help="Symbol to execute")
    parser.add_argument("--interval", type=str, default="15m", help="Timeframe to execute")
    args = parser.parse_args()
    
    run_execution(args.symbol, args.interval)
