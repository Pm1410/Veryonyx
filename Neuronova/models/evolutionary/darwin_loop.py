import os
import sys
import json
import time
import yaml
import shutil
import subprocess
import numpy as np
import multiprocessing as mp
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.evolutionary.population_manager import (
    load_population, update_registry,
    generate_next_uid, load_registry
)
from models.evolutionary.fitness_evaluator import evaluate_population
from utils.logger import info
from models.evolutionary.utils.evolution_logger import init_evolution_log
from models.evolutionary.train_agent_worker import train_agent_from_config
from models.evolutionary.evaluate_darwin_agent import evaluate_darwin_agent

# ✅ Import our unified config generators
from models.evolutionary.seed_agent_generator import generate_fresh_config, generate_mutated_config

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)

# === Config Paths ===
REGISTRY_PATH = "models/evolutionary/model_registry.json"
CONFIG_PATH = "Neuronova/config/darwin_config.yaml"
LOG_PATH = "models/evolutionary/logs/darwin_log.txt"
ELITE_SNAPSHOT_DIR = "Neuronova/models/evolutionary/elite_agents"
GRAVEYARD_DIR = "Neuronova/models/evolutionary/graveyard"

# === Darwin Parameters ===
TOP_K_SURVIVORS = 5
MID_K_MUTATE = 5
BOT_K_REPLACE = 5


def get_next_agent_id():
    registry = load_registry()
    return generate_next_uid(registry)


def load_config(config_path=CONFIG_PATH):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def snapshot_elites(agents):
    os.makedirs(ELITE_SNAPSHOT_DIR, exist_ok=True)
    for agent in agents:
        agent_path = agent.get("path")
        dest = os.path.join(ELITE_SNAPSHOT_DIR, agent["id"])
        if agent_path and os.path.exists(agent_path) and not os.path.exists(dest):
            shutil.copytree(agent_path, dest)
            info(f"📸 Snapshotted elite agent: {agent['id']}")


def run_darwin_loop():
    config = load_config()
    info("🔁 Starting Darwin evolution loop...")
    init_evolution_log()

    # === Step 1: Load population
    population, registry = load_population()
    info(f"Loaded {len(population)} agents.")

    # Ensure scores & paths are always set
    for agent in population:
        reg_entry = registry.get(agent["id"], {})
        score_val = reg_entry.get("score", 0.0) or 0.0
        agent["score"] = float(score_val)
        if "path" not in agent or not agent["path"]:
            p = reg_entry.get("path")
            if not p:
                p = os.path.join("Neuronova", "models_trained", agent["id"])
            agent["path"] = p

    if not population:
        info("⚠️ No agents found — loop aborted.")
        return

    # === Step 2: Sort agents by score
    sorted_agents = sorted(population, key=lambda x: x.get("score", 0.0), reverse=True)

    # === Step 3: Split population
    sustain_agents = sorted_agents[:TOP_K_SURVIVORS]
    mutate_agents = sorted_agents[TOP_K_SURVIVORS:TOP_K_SURVIVORS + MID_K_MUTATE]
    replace_agents = sorted_agents[TOP_K_SURVIVORS + MID_K_MUTATE:TOP_K_SURVIVORS + MID_K_MUTATE + BOT_K_REPLACE]

    info(f"💎 Sustaining agents: {[a['id'] for a in sustain_agents]}")
    info(f"🧬 Mutating agents: {[a['id'] for a in mutate_agents]}")
    info(f"⚰️ Replacing agents: {[a['id'] for a in replace_agents]}")

    # === Step 4: Mutate mid agents in-place (score-based intensity + new config format)
    for agent in mutate_agents:
        score = agent.get("score", 0.0)
        if score < 30:
            intensity = "high"; mut_prob = 0.5
        elif score > 40:
            intensity = "low"; mut_prob = 0.2
        else:
            intensity = "medium"; mut_prob = 0.35

        mutated_config = generate_mutated_config(
            parent=agent,
            mutation_prob=mut_prob,
            intensity=intensity,
            speciation_tag="auto"
        )

        os.makedirs(agent["path"], exist_ok=True)  # ensure dir exists
        cfg_path = os.path.join(agent["path"], "config.yaml")
        with open(cfg_path, "w") as f:
            yaml.safe_dump(mutated_config, f)

        info(f"🔧 Mutated {agent['id']} | Score={score}, Intensity={intensity}, Prob={mut_prob}")

    # === Step 5: Replace weakest with fresh config (same as seeding)
    for agent in replace_agents:
        fresh_config = generate_fresh_config(agent["id"])
        agent_path = agent["path"]
        os.makedirs(agent_path, exist_ok=True)

        # Write fresh config
        with open(os.path.join(agent_path, "config.yaml"), "w") as f:
            yaml.safe_dump(fresh_config, f)
        info(f"♻️ Fresh config generated for replaced agent {agent['id']}")

        # Clear old weights
        for w in ["dreamer_model.pth", "ppo_policy.pth", "ppo_value.pth"]:
            wp = os.path.join(agent_path, w)
            if os.path.exists(wp):
                os.remove(wp)
                info(f"🗑 Deleted old weights: {wp}")

        agent["score"] = 0.0

        meta = {
            "id": agent["id"],
            "type": "dreamer",
            "score": 0.0,
            "status": "active",
            "path": os.path.abspath(agent_path),
            "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        }
        with open(os.path.join(agent_path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # === Step 6: Assemble final training list
    final_agents = sustain_agents + mutate_agents + replace_agents
    agent_ids = [a["id"] for a in final_agents]
    info(f"🚀 Agents to train: {agent_ids}")

    # === Step 7: Train in parallel
    num_workers = config.get("parallel_workers", 4)
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=num_workers) as pool:
        pool.map(train_agent_from_config, agent_ids)


    for agent in final_agents:
        agent_path =  f"Neuronova/models_trained/{agent['id']}/config.yaml"
        if not os.path.exists(agent_path):
            info(f"⚠️ Agent path {agent_path} does not exist after training.")
            continue


        # Evaluate each agent after training
        try:
            evaluate_darwin_agent(agent_path)
        except Exception as e:
            info(f"❌ Evaluation failed for {agent['id']}: {e}")


    # === Step 8: Evaluate population after training
    info("🧪 Evaluating all agents after training...")
    scores = evaluate_population(final_agents, config.get("reward_weights", {}))
    for agent in final_agents:
        agent["score"] = float(scores.get(agent["id"], 0.0))

    # === Step 9: Update registry
    update_registry(final_agents, scores)

    # === Step 10: Snapshot elites
    top_agents = sorted(final_agents, key=lambda x: x["score"], reverse=True)[:TOP_K_SURVIVORS]
    snapshot_elites(top_agents)
    info("✅ Darwin loop complete.")


if __name__ == "__main__":
    run_darwin_loop()
