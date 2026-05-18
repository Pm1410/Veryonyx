import os
import sys
import yaml
import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from models.ssl_encoder import SSLTransformerEncoder
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from models.reinforcement_learning.generate_rl_input import load_rl_input_data
from utils.logger import info, error
from models.dreamer.reward_shaper import RewardShaper


def load_meta_config(agent_path):
    with open(os.path.join(agent_path, "meta.json"), "r") as f:
        meta = json.load(f)
    with open(os.path.join(agent_path, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)
    return meta, config


def save_dummy_eval(agent_path):
    df = pd.DataFrame({"reward": [0.0] * 100})
    df.to_csv(os.path.join(agent_path, "eval_results.csv"), index=False)


def train_rl_agent(agent_path, config):
    try:
        encoder_cfg = config.get("encoder", {})
        use_encoder = encoder_cfg.get("use_ssl_encoder", False)
        encoder = None

        if use_encoder:
            encoder_path = encoder_cfg.get("path", "models_trained/ssl/encoder.pt")
            encoder_config = {
                "input_dim": encoder_cfg.get("input_dim", 232),
                "output_dim": encoder_cfg.get("output_dim", 22),
                "sequence_len": encoder_cfg.get("sequence_len", 30),
                "model_dim": encoder_cfg.get("model_dim", 64),
                "nhead": encoder_cfg.get("nhead", 4),
                "num_layers": encoder_cfg.get("num_layers", 2)
            }

            encoder = SSLTransformerEncoder(**encoder_config)
            encoder.load_state_dict(torch.load(encoder_path))
            encoder.eval()

        # === Load real live data ===
        df_dict = load_rl_input_data()

        env = MultiTFMultiSymbolEnv(
            df_dict=df_dict,
            tp_pct=0.01,
            sl_pct=0.005,
            use_encoder=use_encoder,
            encoder=encoder,
            inference_mode=False,
            device="cpu"
        )

        vec_env = DummyVecEnv([lambda: env])

        # === PPO Config ===
        ppo_cfg = config.setdefault("ppo", {})
        lr = ppo_cfg.get("lr", 0.0003)
        gamma = ppo_cfg.get("gamma", 0.99)
        epochs = ppo_cfg.get("epochs", 10)

        # === Define model paths ===
        policy_path = ppo_cfg.get("policy_path", os.path.join(agent_path, "ppo_policy.pth"))
        value_path = ppo_cfg.get("value_path", os.path.join(agent_path, "ppo_value.pth"))
        ppo_cfg["policy_path"] = policy_path
        ppo_cfg["value_path"] = value_path

        # === Train PPO ===
        model = PPO("MlpPolicy", vec_env, verbose=1,
                    learning_rate=lr, gamma=gamma, n_epochs=epochs,
                    tensorboard_log=os.path.join(agent_path, "tb_logs"))

        model.learn(total_timesteps=50000)

        # === Save model ===
        model.save(policy_path)
        torch.save(model.policy.vf.state_dict(), value_path)

        # === Save updated config with paths ===
        with open(os.path.join(agent_path, "config.yaml"), "w") as f:
            yaml.safe_dump(config, f)

        # === Evaluation ===
        obs = vec_env.reset()
        rewards = []
        for _ in range(env.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = vec_env.step(action)
            rewards.append(np.mean(list(reward[0].values())))
            if all(done[0].values()):
                break

        pd.DataFrame({"reward": rewards}).to_csv(
            os.path.join(agent_path, "eval_results.csv"), index=False)

        info(f"✅ PPO training complete: {agent_path}")

    except Exception as e:
        error(f"❌ Training failed for {agent_path}: {e}")
        save_dummy_eval(agent_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_rl_agent.py <agent_path>")
        sys.exit(1)

    agent_path = sys.argv[1]
    meta, config = load_meta_config(agent_path)
    train_rl_agent(agent_path, config)
