# === train_darwin_agent.py ===
import os
import sys
import yaml
import json
import torch
import pandas as pd
from pathlib import Path
from datetime import datetime

# === Path Setup ===
ROOT = "Neuronova"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.dreamer.dreamer_rl_agent import train_dreamer_ppo
from models.reinforcement_learning.train_rl_agent import train_rl_agent
from utils.logger import logger as _log

# === Load Config Utility ===
def load_config(config_path):
    with open(config_path, 'r') as f:
        if config_path.endswith((".yaml", ".yml")):
            return yaml.safe_load(f)
        elif config_path.endswith(".json"):
            return json.load(f)
        else:
            raise ValueError("Unsupported config format")

# === Save Summary Log ===
def save_training_summary(agent_id, fitness=None, status="success", error=None):
    summary = {
        "agent_id": agent_id,
        "timestamp": datetime.utcnow().isoformat(),
        "fitness": fitness,
        "status": status,
        "error": error
    }
    output_dir = os.path.join("Neuronova","logs", "darwin", "summaries")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{agent_id}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

# === Main Entry: Train Agent ===
def train_agent(agent_id=None, config=None):
    if config is None and agent_id is None:
        raise ValueError("❌ Must provide either config or agent_id.")

    # === Load config from disk if not passed ===
    if config is None:
        agent_path = os.path.join("Neuronova", "models_trained", agent_id)
        config_path = os.path.join(agent_path, "config.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"❌ Config not found: {config_path}")
        config = load_config(config_path)
    else:
        agent_id = config.get("agent_id")
        if not agent_id:
            raise ValueError("❌ Config missing 'agent_id'.")
        agent_path = os.path.normpath(os.path.join(ROOT, "models_trained", agent_id))
        config["agent_path"] = agent_path

    # === Patch basic defaults ===
    config["agent_id"] = agent_id
    config["agent_type"] = config.get("agent_type", "dreamer").lower()
    config["device"] = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    if "paths" not in config or not isinstance(config["paths"], dict):
        config["paths"] = {}

    paths = config["paths"]
    paths.setdefault("model", os.path.join(agent_path, "dreamer_model.pth"))
    paths.setdefault("logs", "logs/")
    paths.setdefault("real_data", "data/live_rl_input")
    paths.setdefault("imagined_data", "data/imagined")
    paths.setdefault("eval", os.path.join(agent_path, "eval_results.csv"))

    # === Ensure symbol_timeframes fallback ===
    config.setdefault("data", {})
    config["data"].setdefault("symbol_timeframes", {
        "BTCUSDT": ["15m"],
        "ETHUSDT": ["15m"]
    })

    if "imagined_data_per_symbol" not in paths:
        paths["imagined_data_per_symbol"] = {}
        for symbol, tfs in config["data"]["symbol_timeframes"].items():
            paths["imagined_data_per_symbol"][symbol] = {}
            for tf in tfs:
                paths["imagined_data_per_symbol"][symbol][tf] = f"Neuronova/data/{symbol}/{tf}/imagined_latents.csv"

    # === Save used config snapshot ===
    # snapshot_path = os.path.join(agent_path, "used_config.yaml")
    # os.makedirs(agent_path, exist_ok=True)
    # with open(snapshot_path, "w") as f:
    #     yaml.safe_dump(config, f)

    _log.info(f"🎯 Training {config['agent_type'].upper()} agent: {agent_id}")

    # === Training Logic ===
    try:
        if config["agent_type"] == "dreamer":
            train_dreamer_ppo(config=config, agent_path=agent_path, agent_id=agent_id)
        elif config["agent_type"] == "ppo":
            train_rl_agent(config=config, agent_id=agent_id)
        else:
            raise ValueError(f"Unknown agent_type: {config['agent_type']}")

        save_training_summary(agent_id, fitness=None)

    except Exception as e:
        _log.error(f"❌ Training failed for {agent_id} | {e}")
        save_training_summary(agent_id, fitness=None, status="failed", error=str(e))
        raise e

# === CLI Entrypoint ===
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("agent_id", type=str, help="ID of the agent (e.g. dreamer_000001)")
    args = parser.parse_args()
    train_agent(agent_id=args.agent_id)
