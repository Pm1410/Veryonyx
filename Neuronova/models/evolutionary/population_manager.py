# === models/evolutionary/population_manager.py ===
import os
import json
import shutil
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.logger import info
from models.evolutionary.agent_wrapper import load_agent_metadata, save_agent_metadata

# === Constants ===
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT_DIR)

REGISTRY_PATH = "Neuronova/models/evolutionary/model_registry.json"
MODELS_DIR = "Neuronova/models_trained"
GRAVEYARD_DIR = "Neuronova/models/evolutionary/graveyard"
SNAPSHOT_DIR = "Neuronova/models/evolutionary/snapshots"
MAX_POPULATION = 3
TOP_K = 1
MIN_SCORE = 0.65


# === Registry Utilities ===
def load_registry():
    print(f"DEBUG: cwd = {os.getcwd()}, REGISTRY_PATH = {REGISTRY_PATH}, exists = {os.path.exists(REGISTRY_PATH)}")
    if not os.path.exists(REGISTRY_PATH):
        os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump({}, f, indent=2)
        return {}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry):
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


# === Load Active Population from Registry ===
def load_population():
    registry = load_registry()
    population = []

    for aid, meta in registry.items():
        if meta.get("status") != "active":
            continue
        try:
            meta["id"] = aid
            if not meta.get("path", "").startswith("Neuronova/"):
                meta["path"] = os.path.join("Neuronova", "models_trained", aid)
            meta["type"] = meta.get("type", "dreamer")
            data = load_agent_metadata(aid, meta)
            population.append(data)
        except Exception as e:
            info(f"⚠️ Skipping {aid}: {str(e)}")

    return population, registry


# === UID Generator ===
def generate_next_uid(registry):
    existing_ids = [
        int(k.split("_")[-1]) for k in registry if k.startswith("dreamer_") and "_" in k
    ]
    next_num = max(existing_ids) + 1 if existing_ids else 1
    return f"dreamer_{next_num:06d}"


# === Prune Weak Agents ===
def prune_weak_agents(population, scores, config):
    registry = load_registry()
    survivors = []

    sorted_agents = sorted(population, key=lambda x: scores.get(x['id'], 0.0), reverse=True)
    top_agents = sorted_agents[:TOP_K]
    remaining_agents = sorted_agents[TOP_K:]

    survivors.extend(top_agents)

    for agent in remaining_agents:
        aid = agent["id"]
        score = scores.get(aid, 0.0)
        if score < MIN_SCORE:
            kill_agent(aid, registry)
        else:
            survivors.append(agent)

    if len(survivors) > MAX_POPULATION:
        survivors = survivors[:MAX_POPULATION]

    save_registry(registry)
    info(f"✅ Survival pass: {len(survivors)} | ☠️ Killed: {len(remaining_agents) - len(survivors) + TOP_K}")
    killed_count = len(remaining_agents) - len(survivors) + TOP_K
    return survivors, killed_count


# === Kill Agent and Move to Graveyard ===
def kill_agent(agent_id, registry):
    agent_path = os.path.join(MODELS_DIR, agent_id)
    dest_path = os.path.join(GRAVEYARD_DIR, agent_id)
    os.makedirs(GRAVEYARD_DIR, exist_ok=True)

    if not os.path.exists(agent_path):
        info(f"⚠️ Agent path not found: {agent_path}")
        registry.pop(agent_id, None)
        return

    if os.path.exists(dest_path):
        backup = f"{dest_path}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        shutil.move(dest_path, backup)
        info(f"📦 Existing graveyard entry backed up: {backup}")

    try:
        shutil.move(agent_path, dest_path)
        info(f"☠️ Agent {agent_id} moved to graveyard")
    except Exception as e:
        info(f"❌ Error moving to graveyard: {e}")

    registry.pop(agent_id, None)


# === Add New Agents to Registry ===
def add_new_agents(agent_dicts):
    registry = load_registry()

    # Count currently active agents
    current_active = len([v for v in registry.values() if v.get("status") == "active"])
    available_slots = MAX_POPULATION - current_active

    if available_slots <= 0:
        info(f"⚠️ Population full ({current_active}/{MAX_POPULATION}). No new agents added.")
        return []

    num_to_add = agent_dicts if isinstance(agent_dicts, int) else len(agent_dicts)
    num_to_add = min(num_to_add, available_slots)
    
    if num_to_add <= 0:
        return []

    info(f"➕ Adding {num_to_add} new agent(s) (max {MAX_POPULATION})")
    added_agents = []

    import yaml
    from models.evolutionary.seed_agent_generator import generate_darwin_feedback_config

    for _ in range(num_to_add):
        uid = generate_next_uid(registry)
        agent_path = os.path.join(MODELS_DIR, uid)
        os.makedirs(agent_path, exist_ok=True)
        
        # Generate the adaptive parameter feedback config
        config = generate_darwin_feedback_config(uid)
        config_path = os.path.join(agent_path, "config.yaml")
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
            
        agent_meta = {
            "id": uid,
            "path": agent_path,
            "status": "active",
            "score": 0.0,
            "created": datetime.now().isoformat(),
            "type": "dreamer"
        }
        
        save_agent_metadata({"id": uid, "meta": agent_meta})
        registry[uid] = agent_meta
        added_agents.append(uid)
        info(f"✨ New agent added with Darwin Adaptive Parameters: {uid}")

    save_registry(registry)
    return added_agents



# === Track Fitness Over Time ===
def append_fitness_history(agent_id, score):
    hist_path = os.path.join(MODELS_DIR, agent_id, "fitness_history.json")

    # ✅ Ensure directory exists before writing
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)

    history = []
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r") as f:
                history = json.load(f)
        except:
            history = []

    history.append({
        "timestamp": datetime.now().isoformat(),
        "score": round(score, 4)
    })

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)



# === Snapshot Top Agents ===
def snapshot_elite_agents(agents, top_k=TOP_K):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    top_agents = sorted(agents, key=lambda a: a["meta"].get("score", 0.0), reverse=True)[:top_k]

    for agent in top_agents:
        src = agent["meta"]["path"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = os.path.join(SNAPSHOT_DIR, f"{agent['id']}_{timestamp}")
        if os.path.exists(src):
            try:
                shutil.copytree(src, dst)
                info(f"📸 Snapshot saved: {dst}")
            except Exception as e:
                info(f"⚠️ Snapshot failed for {agent['id']}: {e}")


# === Registry Update ===
def update_registry(all_agents, scores):
    registry = load_registry()
    for agent in all_agents:
        aid = agent["id"]
        score = scores.get(aid, 0.0)
        meta = agent.get("meta", {})
        meta.update({
            "score": round(score, 4),
            "status": "active"
        })
        registry[aid] = meta
        append_fitness_history(aid, score)

    save_registry(registry)
    snapshot_elite_agents(all_agents, top_k=TOP_K)


# === CLI Test Mode ===
if __name__ == "__main__":
    info("🧪 Running dry test of population manager logic...")

    population, registry = load_population()
    info(f"📋 Loaded population: {len(population)} agents")

    mock_scores = {}
    for i, agent in enumerate(population):
        score = round(1.0 - i * 0.05, 3)
        mock_scores[agent["id"]] = score
        info(f"🧪 {agent['id']} → mock score: {score}")

    update_registry(population, mock_scores)
    survivors, _ = prune_weak_agents(population, mock_scores, config={})
    info(f"🌱 Survivors: {[a['id'] for a in survivors]}")
