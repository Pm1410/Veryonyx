import os
import sys
import yaml
import json
import torch
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import argparse
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from models.reinforcement_learning.generate_rl_input import load_rl_input_data
from utils.logger import info, error

def train_rl_agent(agent_path, config, symbols=["SOLUSDT"], timeframes=["15m"]):
    try:
        # Load the newly merged Meta-King + Labeled data
        df_dict = load_rl_input_data(symbols=symbols, timeframes=timeframes)

        tp_pct = config.setdefault("tp_pct", 0.030)
        sl_pct = config.setdefault("sl_pct", 0.014)
        config.setdefault("max_position_pct", 0.20)
        config.setdefault("fee", 0.0012)

        # Use SubprocVecEnv to run 16 parallel environments to max out CPU cores
        num_envs = 16
        def make_env():
            return MultiTFMultiSymbolEnv(
                df_dict=df_dict,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                max_position_pct=config["max_position_pct"],
                fee=config["fee"]
            )
        
        vec_env = SubprocVecEnv([make_env for _ in range(num_envs)])

        # PPO Configuration
        ppo_cfg = config.setdefault("ppo", {})
        lr = ppo_cfg.get("lr", 0.0003)
        gamma = ppo_cfg.get("gamma", 0.99)
        epochs = ppo_cfg.get("epochs", 10)

        policy_path = ppo_cfg.get("policy_path", os.path.join(agent_path, "ppo_policy.pth"))
        value_path = ppo_cfg.get("value_path", os.path.join(agent_path, "ppo_value.pth"))
        ppo_cfg["policy_path"] = policy_path
        ppo_cfg["value_path"] = value_path

        # Train PPO
        # Increased batch_size and n_steps to push much larger chunks of data to the GPU
        # Added policy_kwargs to increase the neural network size from [64, 64] to [256, 256]
        model = PPO("MlpPolicy", vec_env, verbose=1,
                    learning_rate=lr, gamma=gamma, n_epochs=epochs,
                    n_steps=2048, batch_size=2048,
                    policy_kwargs=dict(net_arch=[256, 256]),
                    tensorboard_log=os.path.join(agent_path, "tb_logs"))

        info(f"🚀 Starting PPO Training for Ultimate Execution Layer on {symbols[0]} ({timeframes[0]})...")
        # Train for a full cycle over the complete dataset (multiple epochs)
        model.learn(total_timesteps=2000000)

        # Save model
        model.save(policy_path)
        
        # SB3 ActorCriticPolicy has value_net, not vf
        if hasattr(model.policy, "value_net"):
            torch.save(model.policy.value_net.state_dict(), value_path)

        with open(os.path.join(agent_path, "config.yaml"), "w") as f:
            yaml.safe_dump(config, f)

        info(f"✅ PPO training complete: {agent_path}")

    except Exception as e:
        error(f"❌ Training failed for {agent_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the RL Execution Agent")
    parser.add_argument("--symbol", type=str, default="SOLUSDT", help="Symbol to train on")
    parser.add_argument("--interval", type=str, default="15m", help="Timeframe interval")
    parser.add_argument("--agent_path", type=str, default="", help="Override agent save path")
    args = parser.parse_args()

    agent_path = args.agent_path if args.agent_path else f"Neuronova/models_trained/assets/{args.symbol}/{args.interval}/reinforcement_learning/"
    
    # create dummy config if not exists
    os.makedirs(agent_path, exist_ok=True)
    if not os.path.exists(os.path.join(agent_path, "config.yaml")):
        with open(os.path.join(agent_path, "config.yaml"), "w") as f:
            yaml.safe_dump({"ppo": {"lr": 0.0003}}, f)
            
    with open(os.path.join(agent_path, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)
        
    train_rl_agent(agent_path, config, symbols=[args.symbol], timeframes=[args.interval])
