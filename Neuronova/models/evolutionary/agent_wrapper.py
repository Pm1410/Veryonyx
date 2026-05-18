# === models/evolutionary/agent_wrapper.py ===
import os
import json
import yaml
from datetime import datetime

ROOT_DIR = os.path.abspath("Neuronova/models_trained")  # ✅ Base path for agents
META_FILE = "meta.json"
CONFIG_FILE = "config.yaml"

def load_agent_metadata(agent_id, meta):
    # ✅ Ensure agent path is absolute and under Neuronova/models_trained
    if "path" not in meta or not meta["path"]:
        meta["path"] = os.path.join(ROOT_DIR, agent_id)
    elif not os.path.isabs(meta["path"]):
        meta["path"] = os.path.abspath(meta["path"])

    return {
        "id": agent_id,
        "meta": meta
    }

def save_agent_metadata(agent):
    meta = agent["meta"]
    aid = agent["id"]

    # ✅ Correct the agent path to Neuronova/models_trained/<agent_id>
    if "path" not in meta or not meta["path"]:
        meta["path"] = os.path.join(ROOT_DIR, aid)
    elif not os.path.isabs(meta["path"]):
        meta["path"] = os.path.abspath(meta["path"])

    agent_path = meta["path"]
    os.makedirs(agent_path, exist_ok=True)

    # === Save meta.json ===
    meta_path = os.path.join(agent_path, META_FILE)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # === Save config.yaml if not exists ===
    config_path = os.path.join(agent_path, CONFIG_FILE)
    if not os.path.exists(config_path):
        default_config = {
            "lr": 0.0003,
            "epochs": 30,
            "hidden_size": 256
        }
        with open(config_path, "w") as f:
            yaml.safe_dump(default_config, f)
