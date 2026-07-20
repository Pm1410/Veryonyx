# === models/reinforcement_learning/evaluate_rl_agent.py ===

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import multiprocessing as mp
from multiprocessing import cpu_count
import torch
import torch.nn as nn
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from models.reinforcement_learning import simulate_rl_env
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from utils import logger as _log
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from models.ssl_encoder import load_ssl_encoder, FusionEncoder

ROOT = "Neuronova"
MODEL_PATH = os.path.join(ROOT, "models_trained/dreamer_000003/ppo_policy.pth")
SSL_ENCODER_DIR = os.path.join(ROOT, "models/trained/ssl")
DETAILED_PATH = os.path.join(ROOT, "reporting", "rl_evaluation_detailed.csv")
SUMMARY_PATH = os.path.join(ROOT, "reporting", "backtest_summary.csv")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVALS = ["15m"]
EPISODES = 10
STEP_CAP = 1000
SEED = 42

ENC_INPUT_DIM = 232
ENC_MODEL_DIM = 64
ENC_NHEAD = 4
ENC_NUM_LAYERS = 2
ENC_LATENT_DIM = 22

def sharpe_ratio(returns: np.ndarray, freq: float = 1.0):
    std = returns.std()
    return 0.0 if std == 0 or np.isnan(std) else (returns.mean() / std) * np.sqrt(freq)

def load_df_dict(symbols, timeframes, data_folder="Neuronova/data", filename="labeled_elite.parquet"):
    df_dict = {}
    for symbol in symbols:
        df_dict[symbol] = {}
        for tf in timeframes:
            file_path = os.path.join(data_folder, symbol, tf, filename)
            if not os.path.exists(file_path):
                file_path = os.path.join("data", symbol, tf, filename)
            try:
                df = pd.read_parquet(file_path)
                if df.empty or len(df) < 5 or len(df.columns) < 5:
                    print(f"⚠️ Skipping: {symbol}-{tf} due to insufficient data")
                    continue
                
                # Convert key price columns safely to float
                price_cols = ['open', 'high', 'low', 'close']
                for col in price_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)

                # Drop non-numeric columns except for required ones like 'close'
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                required_cols = ['close']
                final_cols = list(set(numeric_cols + required_cols))
                df = df[final_cols]
                
                df_dict[symbol][tf] = df.astype(np.float32)
            except Exception as e:
                print(f"❌ Error loading {symbol}-{tf}: {e}")
    return df_dict

def load_dreamer_policy(path, obs_dim=22, action_dim=5, device="cuda"):
    policy = DreamerPPOPolicy(obs_dim=obs_dim, action_dim=action_dim).to(device)
    state_dict = torch.load(path, map_location=device)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy

def run_episode(args):
    symbols, interval, ep, model_path, reward_shaping, max_steps = args
    if isinstance(symbols, str):
        symbols = [symbols]

    from models.reinforcement_learning.generate_rl_input import load_rl_input_data
    df_dict = load_rl_input_data(symbols=symbols, timeframes=[interval])
    
    # Load imagined data
    imagined_data = {}
    for symbol in symbols:
        imagined_data[symbol] = {}
        latent_path = f"Neuronova/data/{symbol}/{interval}/imagined_latents.csv"
        if not os.path.exists(latent_path):
            latent_path = f"data/{symbol}/{interval}/imagined_latents.csv"
        if os.path.exists(latent_path):
            df_lat = pd.read_csv(latent_path)
            df_lat = df_lat.select_dtypes(include=[np.number])
            imagined_data[symbol][interval] = df_lat.values.astype(np.float32)
        else:
            imagined_data[symbol][interval] = np.zeros((10000, 129), dtype=np.float32)

    # Initialize environment with multi-symbol configuration matching training
    env = MultiTFMultiSymbolEnv(
        df_dict=df_dict,
        imagined_data=imagined_data,
        symbols=symbols,
        interval=interval,
        seed=SEED + ep,
        reward_shaping=reward_shaping,
        fusion_mode=True,
        use_encoder=False,
        bypass_ppo=False
    )
    
    # Calculate input dim dynamically based on loaded data
    total_input_dim = env.observation_space.shape[0]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fusion_encoder = FusionEncoder(input_dim=total_input_dim, output_dim=22).to(device)
    fusion_path = "Neuronova/models/trained/Assets/Global/Predictive Models/fusion_encoder/fusion_encoder_weights.pth"
    if not os.path.exists(fusion_path):
        fusion_path = "Neuronova/models/trained/fusion_encoder_weights.pth"
    if os.path.exists(fusion_path):
        fusion_encoder.load_state_dict(torch.load(fusion_path, map_location=device))
    fusion_encoder.eval()

    policy = load_dreamer_policy(model_path, obs_dim=22, action_dim=5, device=device)
    
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    done = False
    total_reward = 0.0
    step_count = 0
    rewards, actions, prices = [], [], []
    t0 = time.time()

    # Episode loop
    step_limit = max_steps if max_steps is not None else STEP_CAP
    while not done and step_count < step_limit:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            latent_obs = fusion_encoder(obs_tensor)
            logits = policy(latent_obs)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample().item()

        obs, reward, terminated, truncated, info = env.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]
            
        total_reward += reward
        done = terminated or truncated
        
        rewards.append(reward)
        actions.append(action)
        prices.append(env._get_price(symbols[0]))
        step_count += 1

    # Drawdown calculation
    equity_curve = [1000.0]
    eq = 1000.0
    for r in rewards:
        eq += r
        equity_curve.append(eq)
        
    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = (peaks - equity_curve) / peaks
    drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "episode": ep + 1,
        "symbol": "/".join(symbols),
        "interval": interval,
        "total_reward": float(total_reward),
        "steps": step_count,
        "max_drawdown": float(drawdown),
        "equity_curve": equity_curve,
        "price_series": prices,
        "actions": actions,
        "rewards": rewards,
        "initial_equity": 1000,
    }

def evaluate_rl(symbols=SYMBOLS, intervals=INTERVALS, model_path=MODEL_PATH, episodes=EPISODES, reward_shaping=False, max_steps=None):
    _log.info(f"🧪 Evaluating PPO RL Agent: symbols={symbols}, intervals={intervals}, episodes={episodes}, shaping={reward_shaping}, max_steps={max_steps}")
    os.makedirs(os.path.dirname(DETAILED_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)

    tasks = []
    for interval in intervals:
        for ep in range(episodes):
            tasks.append((symbols, interval, ep, model_path, reward_shaping, max_steps))
            
    ctx = mp.get_context('spawn')
    max_eval_processes = min(2, len(tasks)) # Safe limit for 8GB VRAM
    with ctx.Pool(processes=max_eval_processes) as pool:
        records = pool.map(run_episode, tasks)
        
    all_equity_curve, all_prices, all_actions, all_rewards = [], [], [], []
    for rec in records:
        ps = rec.get("price_series", [])
        all_prices.extend(ps)

    df = pd.DataFrame(records)
    df.to_csv(DETAILED_PATH, index=False)
    _log.success(f"Saved detailed results to {DETAILED_PATH}")

    summary_records = []
    for (symbol, interval), group in df.groupby(["symbol", "interval"]):
        rewards = group["total_reward"].values
        summary_records.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "interval": interval,
            "model": "dreamer_ppo",
            "return_pct": round(rewards.mean() * 100, 4),
            "winrate": round((rewards > 0).mean(), 4),
            "sharpe": round(sharpe_ratio(rewards), 4),
            "avg_steps": int(group["steps"].mean()),
            "avg_max_drawdown": round(group["max_drawdown"].mean(), 4),
        })

    summary_df = pd.DataFrame(summary_records)
    if os.path.exists(SUMMARY_PATH):
        try:
            existing = pd.read_csv(SUMMARY_PATH)
            summary_df = pd.concat([existing, summary_df], ignore_index=True)
        except:
            pass
    summary_df.to_csv(SUMMARY_PATH, index=False)
    _log.success(f"Updated summary at {SUMMARY_PATH}")

    offset = 1000.0
    for rec in records:
        curve = rec.get("equity_curve", [])
        if curve:
            # curve starts at 1000.0, so we subtract 1000.0 before adding offset
            # to ensure a seamless connection between episodes
            adjusted_curve = (np.array(curve) - 1000.0 + offset).tolist()
            if not all_equity_curve:
                all_equity_curve.extend(adjusted_curve)
            else:
                # drop the first element to avoid duplicate timestamps at the seam
                all_equity_curve.extend(adjusted_curve[1:])
            offset = all_equity_curve[-1]
        all_actions.extend(rec.get("actions", []))
        all_rewards.extend(rec.get("rewards", []))

    return {
        "rewards": all_rewards,
        "episode_rewards": df["total_reward"].tolist(),
        "equity_curve": all_equity_curve,
        "initial_equity": 1000,
        "prices": all_prices,
        "actions": all_actions,
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    parser.add_argument("--interval", type=str, default=INTERVALS[0])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--reward_shaping", action="store_true", help="Enable reward shaping")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH, help="Path to ppo_policy.pth weights")
    args = parser.parse_args()

    evaluate_rl(
        symbols=args.symbols,
        intervals=[args.interval],
        episodes=args.episodes,
        model_path=args.model_path,
        reward_shaping=args.reward_shaping
    )
