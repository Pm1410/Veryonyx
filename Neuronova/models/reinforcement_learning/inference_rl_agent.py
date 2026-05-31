import os
import sys
import argparse
import yaml
import torch
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from stable_baselines3 import PPO
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from models.reinforcement_learning.generate_rl_input import load_rl_input_data

def run_inference(agent_path, symbols, timeframes, output_path="predictions.parquet"):
    """Run the trained PPO agent on the full dataset and store action decisions.
    Args:
        agent_path (str): Path where the trained policy.pth is stored.
        symbols (list): List of symbols to evaluate (usually a single symbol).
        timeframes (list): List of timeframes (e.g., ["15m"]).
        output_path (str): Where to save the decisions (Parquet).
    """
    # Load configuration to get same env hyper‑parameters
    cfg_path = os.path.join(agent_path, "config.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Load the data (king_meta + labeled) – same function used for training
    df_dict = load_rl_input_data(symbols=symbols, timeframes=timeframes)

    env = MultiTFMultiSymbolEnv(
        df_dict=df_dict,
        tp_pct=cfg.get("tp_pct", 0.015),
        sl_pct=cfg.get("sl_pct", 0.005),
        max_position_pct=cfg.get("max_position_pct", 0.20),
        fee=cfg.get("fee", 0.0012)
    )

    # Load the saved PPO policy
    policy_path = os.path.join(agent_path, "ppo_policy.pth")
    model = PPO.load(policy_path, env=env)
    
    # Prepare a dataframe to collect results
    records = []
    obs, _ = env.reset()
    done = False
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        # Step the environment – it returns the next observation and a reward value
        next_obs, reward, done, _, info = env.step(action)
        # Pull timestamp from the underlying dataframe for traceability
        sym = env.symbols[0]
        tf = env.timeframes[0]
        idx = env.indices[sym]
        ts = env.df_dict[sym][tf].iloc[idx]["timestamp"]
        records.append({
            "timestamp": ts,
            "symbol": sym,
            "timeframe": tf,
            "action": int(action),
            "reward": float(reward)
        })
        obs = next_obs

    # Save to Parquet for downstream consumption (e.g., live‑trading module)
    out_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    print(f"✅ Inference completed – {len(out_df)} decisions written to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with the trained RL Execution Layer")
    parser.add_argument("--symbol", type=str, default="SOLUSDT", help="Symbol to evaluate")
    parser.add_argument("--interval", type=str, default="15m", help="Timeframe interval")
    parser.add_argument("--agent_path", type=str, required=True, help="Folder where the trained PPO model lives")
    parser.add_argument("--output", type=str, default="predictions.parquet", help="Path to store the decision parquet file")
    args = parser.parse_args()

    run_inference(
        agent_path=args.agent_path,
        symbols=[args.symbol],
        timeframes=[args.interval],
        output_path=args.output
    )
