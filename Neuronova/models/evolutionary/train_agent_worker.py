# === models/evolutionary/train_agent_worker.py ===
import os
import sys
import json
import yaml
import torch
import pandas as pd
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.logger import info
from models.dreamer.dreamer_rl_agent import train_dreamer_ppo
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv  # 🚨 NEW IMPORT
from models.evolutionary.evaluate_darwin_agent import evaluate_darwin_agent

# === Set Working Dir ===
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# === Imports ===

# === Constants ===
TEMPLATE_CONFIG_PATH = "Neuronova/config/dreamer_config.yaml"
AGENT_ROOT = "Neuronova/models_trained"
DEFAULT_META = {"type": "dreamer"}

def save_eval_result(agent_path: str, reward: float):
    df = pd.DataFrame({"reward": [reward] * 50})
    df.to_csv(os.path.join(agent_path, "eval_results.csv"), index=False)
    info(f"📄 Saved eval_results.csv to {agent_path} with reward={reward:.2f}")

def save_real_eval_result(agent_path: str, reward: float):  # 🚨 NEW
    df = pd.DataFrame({"real_reward": [reward] * 50})
    df.to_csv(os.path.join(agent_path, "real_eval_results.csv"), index=False)
    info(f"📄 Saved real_eval_results.csv to {agent_path} with reward={reward:.2f}")

def ensure_agent_folder(agent_path, agent_id):
    if not isinstance(agent_path, str) or not agent_path:
        raise ValueError(f"Invalid agent_path for {agent_id}: {agent_path}")
    if not os.path.exists(agent_path):
        info(f"📁 Creating folder for new agent: {agent_id}")
        os.makedirs(agent_path, exist_ok=True)
        if not os.path.exists(TEMPLATE_CONFIG_PATH):
            raise FileNotFoundError(f"Template config not found: {TEMPLATE_CONFIG_PATH}")
        with open(TEMPLATE_CONFIG_PATH, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        with open(os.path.join(agent_path, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f)
        with open(os.path.join(agent_path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(DEFAULT_META, f, indent=2)

def load_meta_config(agent_path):
    with open(os.path.join(agent_path, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(agent_path, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return meta, config

def patch_config_defaults(config, agent_path, agent_id):
    config["agent_id"] = agent_id
    config["agent_path"] = agent_path
    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    config.setdefault("paths", {})
    paths = config["paths"]
    paths.setdefault("real_data", "Neuronova/data")
    paths.setdefault("imagined_data", "Neuronova/data")
    paths.setdefault("logs", "logs/")
    paths.setdefault("model_dir", agent_path)
    paths["model"] = os.path.join(agent_path, "dreamer_model.pth")
    paths["eval"] = os.path.join(agent_path, "eval_results.csv")
    paths["ppo_policy"] = os.path.join(agent_path, "ppo_policy.pth")
    paths["ppo_value"] = os.path.join(agent_path, "ppo_value.pth")

    config.setdefault("ppo", {})
    config["ppo"].setdefault("policy_path", paths["ppo_policy"])
    config["ppo"].setdefault("value_path", paths["ppo_value"])
    config["ppo"].setdefault("batch_size", 96)
    config["ppo"].setdefault("epochs", 20)
    config["ppo"].setdefault("lr", 0.00027)

    config.setdefault("epochs", 25)
    config.setdefault("lr", 0.00025)
    config.setdefault("gamma", 0.965)

    config.setdefault("data", {})
    config["data"].setdefault("symbol_timeframes", {
        "BTCUSDT": ["15m"],
        "ETHUSDT": ["15m"]
    })

    config.setdefault("eval", {})
    config["eval"]["max_steps"] = 5000

    if "imagined_data_per_symbol" not in paths:
        paths["imagined_data_per_symbol"] = {
            symbol: {
                tf: f"Neuronova/data/{symbol}/{tf}/imagined_latents.csv"
                for tf in tfs
            } for symbol, tfs in config["data"]["symbol_timeframes"].items()
        }

    return config

def save_dummy_eval(agent_path):
    dummy = pd.DataFrame({"reward": [0.0] * 50})
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dummy.to_csv(os.path.join(agent_path, "eval_results.csv"), index=False)
    

def summarize_rewards(agent_path):
    try:
        df = pd.read_csv(os.path.join(agent_path, "eval_results.csv"))
        mean_reward = df["reward"].mean()
        info(f"📊 Eval Summary → mean reward: {round(mean_reward, 4)}")
    except:
        info("⚠️ No valid eval file found.")

def train_agent_from_config_object(config, agent_path, agent_id):
    try:
        config = patch_config_defaults(config, agent_path, agent_id)
        if isinstance(config.get("data"), str):
            imagined_path = config["data"]
            symbols = config.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "DOGEUSDT", "BNBUSDT"])
            timeframes = config.get("symbol_timeframes", ["15m"])
            df_dict = {}

            for sym in symbols:
                df_dict[sym] = {}
                for tf in timeframes:
                    latent_path = os.path.join("Neuronova/data", sym, tf, imagined_path)
                    if os.path.exists(latent_path):
                        df = pd.read_csv(latent_path)
                        df_dict[sym][tf] = df
                    else:
                        info(f"⚠️ Missing latent file: {latent_path}")
                        df_dict[sym][tf] = pd.DataFrame()

            config["data"] = df_dict

        mean_reward = train_dreamer_ppo(agent_path, config, agent_id=agent_id)
        # evaluate_darwin_agent(f"{agent_path}/config.yaml")
        # # save_eval_result(agent_path, mean_reward)
        # summarize_rewards(agent_path)

        # # 🧪 Evaluate on real env and log
        # try:
        #     df_dict = config["data"]
        #     if isinstance(df_dict, str):
        #         raise ValueError("Data config is still a string — can't evaluate real env.")

        #     # ✅ Sanity check for types
        #     for symbol in df_dict:
        #         for tf in df_dict[symbol]:
        #             val = df_dict[symbol][tf]
        #             if isinstance(val, list):
        #                 df_dict[symbol][tf] = pd.DataFrame(val)
        #             elif not isinstance(val, pd.DataFrame):
        #                 raise TypeError(f"Data for {symbol}-{tf} is not a DataFrame (got {type(val)}).")

        #     env = MultiTFMultiSymbolEnv(df_dict, max_steps=5000, inference_mode=True)

        #     obs, _ = env.reset()
        #     total_reward = 0.0
        #     done = False

        #     while not done:
        #         action = 1  # hold
        #         obs, reward, terminated, truncated, _ = env.step(action)
        #         total_reward += reward
        #         done = terminated or truncated

        #     real_mean_reward = total_reward
        #     save_real_eval_result(agent_path, real_mean_reward)
        #     info(f"🔎 Real Env Eval → mean reward: {round(real_mean_reward, 4)}")

        # except Exception as eval_err:
        #     info(f"⚠️ Skipping real env eval: {str(eval_err)}")

        return mean_reward
    except Exception as e:
        info(f"❌ Training failed for {agent_id}: {e}")
        traceback.print_exc()
        save_dummy_eval(agent_path)
        return 0.0

def train_agent_from_config(agent_id):
    t0 = datetime.now()
    agent_path = os.path.join("Neuronova", "models_trained", agent_id)

    ensure_agent_folder(agent_path, agent_id)
    meta, config = load_meta_config(agent_path)
    config = patch_config_defaults(config, agent_path, agent_id)
    config["path"] = agent_path

    reward_cfg_path = "config/best_reward_config.yaml"
    if os.path.exists(reward_cfg_path):
        with open(reward_cfg_path, "r") as f:
            best_reward = yaml.safe_load(f)
        config["reward_weights"] = best_reward.get("reward_weights", {})

    with open(os.path.join(agent_path, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    info(f"🛠️ Training Darwin agent: {agent_id} | type: {meta.get('type', 'dreamer')}")
    train_agent_from_config_object(config, agent_path, agent_id)

    elapsed = (datetime.now() - t0).total_seconds()
    info(f"✅ Finished training {agent_id} in {elapsed:.2f} seconds.")
    return 0

train_worker_from_id = train_agent_from_config

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_agent_worker.py <agent_id>")
        sys.exit(1)
    status = train_agent_from_config(sys.argv[1])
    sys.exit(status)
