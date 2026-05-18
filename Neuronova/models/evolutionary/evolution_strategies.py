import os
import random
import shutil
import yaml
import numpy as np
from datetime import datetime
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.logger import info
from models.evolutionary.seed_agent_generator import generate_mutated_config  # ✅ Import the new function

# === Constants ===
MODELS_DIR = os.path.join("Neuronova", "models_trained")
BASE_CONFIG_NAME = "config.yaml"
META_FILE = "meta.json"
EVAL_FILE = "eval_results.csv"
GRAVEYARD_DIR = "models_graveyard/"

# === Helper: Get next available agent index ===
def get_next_agent_index():
    existing_ids = [d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d))]
    indices = []
    for agent_id in existing_ids:
        try:
            prefix, idx = agent_id.split("_")
            indices.append(int(idx))
        except:
            continue
    max_idx = max(indices) if indices else -1
    return max_idx + 1

# === Generate Mutants ===
def generate_mutants(survivors, config, scores=None):
    info("🔁 [Mutation] Mutating existing survivors...")
    mutation_prob = config.get("mutation_prob", 0.3)

    for agent in survivors:
        parent_score = scores.get(agent["id"], 0.5) if scores else 0.5
        if parent_score < 30:
            intensity = "high"
        elif parent_score > 40:
            intensity = "low"
        else:
            intensity = "medium"

        speciation_tag = agent.get("meta", {}).get("mutation", "base")

        mutate_agent(
            agent,
            mutation_prob,
            intensity=intensity,
            speciation_tag=speciation_tag,
            overwrite_existing=True  # ✅ Force in-place updates
        )

        info(f"🧬 Mutated {agent['id']} | Intensity: {intensity}")

    return survivors

# === Mutate Single Agent — uses generate_mutated_config from seed_agent_generator ===
def mutate_agent(parent, mutation_prob, intensity="medium", speciation_tag="base", agent_index=None, overwrite_existing=False):
    parent_path = os.path.join(MODELS_DIR, parent["id"])
    if not os.path.exists(parent_path):
        raise FileNotFoundError(f"❌ Parent model path not found: {parent_path}")

    # ✅ Use the unified generator to keep structure consistent
    new_config = generate_mutated_config(
        parent,
        mutation_prob=mutation_prob,
        intensity=intensity,
        speciation_tag=speciation_tag
    )

    parent_config_path = os.path.join(parent_path, BASE_CONFIG_NAME)

    if overwrite_existing:
        # Save generated mutated config to agent's config.yaml
        with open(parent_config_path, "w") as f:
            yaml.safe_dump(new_config, f)

        # Update meta.json in agent folder with flat registry style
        meta = {
            "id": parent["id"],
            "type": "dreamer",
            "score": parent.get("score", 0.0),
            "status": "active",
            "path": os.path.abspath(parent_path),
            "created": parent.get("meta", {}).get("created", datetime.now().strftime("%Y-%m-%dT%H:%M:%S"))
        }
        with open(os.path.join(parent_path, META_FILE), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return {
            "id": meta["id"],
            "type": meta["type"],
            "score": meta["score"],
            "status": meta["status"],
            "path": meta["path"],
            "created": meta["created"]
        }
    else:
        # If creating as a new agent (not overwrite)
        new_index = get_next_agent_index()
        new_agent_id = f"dreamer_{new_index:06d}"
        new_agent_path = os.path.join(MODELS_DIR, new_agent_id)
        os.makedirs(new_agent_path, exist_ok=True)

        # Save config for new agent
        with open(os.path.join(new_agent_path, BASE_CONFIG_NAME), "w") as f:
            yaml.safe_dump(new_config, f)

        # Meta for new agent
        meta = {
            "id": new_agent_id,
            "type": "dreamer",
            "score": 0.0,
            "status": "active",
            "path": os.path.abspath(new_agent_path),
            "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        }
        with open(os.path.join(new_agent_path, META_FILE), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return meta

# === Alternate next agent index finder ===
def get_next_agent_index(max_cap=15):
    existing_ids = []
    for fname in os.listdir(MODELS_DIR):
        if fname.startswith("dreamer_"):
            try:
                idx = int(fname.split("_")[1])
                existing_ids.append(idx)
            except:
                pass
    existing_ids = sorted(set(existing_ids))
    for i in range(1, max_cap + 1):
        if i not in existing_ids:
            return i
    return None  # 🚨 Cap reached
