# === models/evolutionary/seed_agent_generator.py ===
import os
import json
import yaml
import random
from copy import deepcopy
from datetime import datetime
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from utils.logger import info

# === Set working directory ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)

# === Constants ===
NUM_AGENTS = 15
AGENT_TYPE = "dreamer"
BASE_DIR = "Neuronova/models_trained"
DATA_SUBDIR = os.path.join("Neuronova", "data")
SSL_SUBDIR = os.path.join("Neuronova", "models", "trained", "ssl")
LOGS_SUBDIR = os.path.join(BASE_DIR, "logs")
REGISTRY_PATH = "Neuronova/models/evolutionary/model_registry.json"

DEFAULT_SYMBOL_TIMEFRAMES = {
    "BTCUSDT": ["15m"],
    "ETHUSDT": ["15m"],
    "SOLUSDT": ["15m"],
}

def generate_fresh_config(agent_id):
    """
    Create a fresh clean config dict for new or replaced agents
    with consistent structure like your working agent (e.g. dreamer_000007)
    """
    use_ssl = random.choice([True])

    env_config = {
        "initial_balance": 1000.0,
        "slippage": 0.001,
        "fee": 0.001,
        "hold_penalty": round(random.uniform(-0.002, -0.0005), 6),
        "tp_pct": round(random.uniform(0.008, 0.015), 4),
        "sl_pct": round(random.uniform(0.003, 0.006),4),
        "use_ssl_encoder": use_ssl,
        "observation_dim": 22 if use_ssl else 232
    }

    reward_shaper_config = {
        "alpha": round(random.uniform(1.0, 1.5), 2),
        "beta": round(random.uniform(0.01, 0.05), 3),
        "gamma": round(random.uniform(0.6, 0.95), 2),
        "entropy_type": random.choice(["squared", "abs"]),
        "introspect": False,
        "use_custom_metric": True,
        "use_entropy_bonus": True,
        "use_latent_norm": True
    }

    imagined_data_paths = {}
    encoder_paths = {}

    for symbol, tfs in DEFAULT_SYMBOL_TIMEFRAMES.items():
        imagined_data_paths[symbol] = {}
        if use_ssl:
            encoder_paths[symbol] = {}
        for tf in tfs:
            latent_path = f"{DATA_SUBDIR}/{symbol}/{tf}/imagined_latents.csv"
            imagined_data_paths[symbol][tf] = latent_path.replace("\\", "/")
            if use_ssl:
                encoder_path = f"{SSL_SUBDIR}/{symbol}_{tf}_encoder.pth"
                encoder_paths[symbol][tf] = encoder_path.replace("\\", "/")

    agent_path = f"{BASE_DIR}/{agent_id}".replace("\\", "/")

    config = {
        "agent_id": agent_id,
        "agent_path": agent_path,
        "agent_type": AGENT_TYPE,
        "epochs": random.choice([8, 10, 12]),
        "lr": round(random.uniform(0.00012, 0.00035), 6),
        "gamma": round(random.uniform(0.96, 0.995), 3),
        "hidden_size": random.choice([128, 256, 320]),
        "reward_shaping": random.choice(["tp_sl", "macro", "composite"]),
        "regime_weighting": True,
        "reward_shaper": reward_shaper_config,
        "data": {
            "symbol_timeframes": DEFAULT_SYMBOL_TIMEFRAMES
        },
        "env": env_config,
        "ppo": {
            "batch_size": random.choice([64, 96, 128]),
            "epochs": random.choice([8, 10, 12]),
            "lr": round(random.uniform(0.00015, 0.00035), 6),
            "symbols": list(DEFAULT_SYMBOL_TIMEFRAMES.keys()),
            "policy_path": f"Neuronova/{agent_path}/ppo_policy.pth",
            "value_path": f"Neuronova/{agent_path}/ppo_value.pth"
        },
        "paths": {
            "real_data": DATA_SUBDIR.replace("\\", "/"),
            "imagined_data": DATA_SUBDIR.replace("\\", "/"),
            "imagined_data_per_symbol": imagined_data_paths,
            "logs": LOGS_SUBDIR.replace("\\", "/"),
            "eval": f"{agent_path}/eval_rewards.csv",
            "model_dir": agent_path,
            "model": f"{agent_path}/dreamer_model.pth",
            "ppo_policy": f"{agent_path}/ppo_policy.pth",
            "ppo_value": f"{agent_path}/ppo_value.pth"
        },
        "eval": {
            "max_steps": 1000,
            "episodes": 10
        }
    }

    if use_ssl:
        config["encoder"] = {
            "use_ssl_encoder": True,
            "input_dim": 232,
            "output_dim": 22,
            "sequence_len": 30,
            "model_dim": 64,
            "nhead": 4,
            "num_layers": 2,
            "paths": encoder_paths
        }

    return config

def generate_mutated_config(parent, mutation_prob=0.3, intensity="medium", speciation_tag="base"):
    """
    Create a mutated config based on parent config but preserving structure,
    mutating specific params and fixing paths for imagined data and encoder.
    """
    parent_path = os.path.join(BASE_DIR, parent["id"])
    parent_config_path = os.path.join(parent_path, "config.yaml")
    if not os.path.exists(parent_config_path):
        raise FileNotFoundError(f"Parent config not found: {parent_config_path}")

    with open(parent_config_path, "r") as f:
        config = yaml.safe_load(f)

    new_config = deepcopy(config)

    def mutate_param(key, value, scale=1.0, method="scale", bounds=None):
        import numpy as np
        if method == "scale":
            new_val = value * np.random.uniform(1 - scale, 1 + scale)
        elif method == "offset":
            new_val = value + np.random.uniform(-scale, scale)
        else:
            new_val = value
        if bounds:
            new_val = max(bounds[0], min(bounds[1], new_val))
        return round(new_val, 6) if isinstance(value, float) else int(new_val)

    # Intensity mapping for scale
    scales = {"high": 0.4, "medium": 0.2, "low": 0.05}
    scale = scales.get(intensity, 0.2)

    param_space = {
        "lr": {"scale": scale, "method": "scale", "bounds": (1e-5, 1e-2)},
        "epochs": {"scale": 2, "method": "offset", "bounds": (5, 15)},
        "hidden_size": {"scale": 64, "method": "offset", "bounds": (32, 1024)},
        "gamma": {"scale": 0.01, "method": "offset", "bounds": (0.90, 0.999)}
    }

    mutation_log = {}

    for param, settings in param_space.items():
        if param in new_config and random.random() < mutation_prob:
            old_val = new_config[param]
            new_val = mutate_param(param, old_val, **settings)
            new_config[param] = new_val
            mutation_log[param] = (old_val, new_val)
            info(f"🔧 {param} mutated: {old_val} → {new_val}")

    # Synchronize PPO parameters with top level
    if "ppo" in new_config:
        new_config["ppo"]["epochs"] = new_config["epochs"]
        new_config["ppo"]["lr"] = new_config["lr"]

    # 🧬 Mutate Reward genes inside reward_shaper
    if "reward_shaper" in new_config:
        shaper = new_config["reward_shaper"]
        if random.random() < mutation_prob:
            old_val = shaper.get("alpha", 1.2)
            new_val = mutate_param("alpha", old_val, scale=0.1, method="offset", bounds=(0.5, 3.0))
            shaper["alpha"] = new_val
            mutation_log["reward_shaper.alpha"] = (old_val, new_val)
            info(f"🔧 reward_shaper.alpha mutated: {old_val} → {new_val}")
        if random.random() < mutation_prob:
            old_val = shaper.get("beta", 0.03)
            new_val = mutate_param("beta", old_val, scale=0.01, method="offset", bounds=(0.001, 0.2))
            shaper["beta"] = new_val
            mutation_log["reward_shaper.beta"] = (old_val, new_val)
            info(f"🔧 reward_shaper.beta mutated: {old_val} → {new_val}")
        if random.random() < mutation_prob:
            old_val = shaper.get("gamma", 0.8)
            new_val = mutate_param("gamma", old_val, scale=0.05, method="offset", bounds=(0.1, 1.0))
            shaper["gamma"] = new_val
            mutation_log["reward_shaper.gamma"] = (old_val, new_val)
            info(f"🔧 reward_shaper.gamma mutated: {old_val} → {new_val}")

    # 💰 Mutate Env genes
    if "env" in new_config:
        env_c = new_config["env"]
        if random.random() < mutation_prob:
            old_val = env_c.get("hold_penalty", -0.001)
            new_val = mutate_param("hold_penalty", old_val, scale=0.0002, method="offset", bounds=(-0.01, 0.0))
            env_c["hold_penalty"] = new_val
            mutation_log["env.hold_penalty"] = (old_val, new_val)
            info(f"🔧 env.hold_penalty mutated: {old_val} → {new_val}")
        if random.random() < mutation_prob:
            old_val = env_c.get("tp_pct", 0.01)
            new_val = mutate_param("tp_pct", old_val, scale=0.001, method="offset", bounds=(0.005, 0.03))
            env_c["tp_pct"] = new_val
            mutation_log["env.tp_pct"] = (old_val, new_val)
            info(f"🔧 env.tp_pct mutated: {old_val} → {new_val}")
        if random.random() < mutation_prob:
            old_val = env_c.get("sl_pct", 0.005)
            new_val = mutate_param("sl_pct", old_val, scale=0.0005, method="offset", bounds=(0.001, 0.01))
            env_c["sl_pct"] = new_val
            mutation_log["env.sl_pct"] = (old_val, new_val)
            info(f"🔧 env.sl_pct mutated: {old_val} → {new_val}")

    # Patch imagined_data_per_symbol paths consistently
    symbol_timeframes = new_config.get("data", {}).get("symbol_timeframes", {})
    new_config.setdefault("paths", {})
    new_config["paths"].setdefault("imagined_data_per_symbol", {})
    for symbol, tfs in symbol_timeframes.items():
        new_config["paths"]["imagined_data_per_symbol"].setdefault(symbol, {})
        for tf in tfs:
            new_config["paths"]["imagined_data_per_symbol"][symbol][tf] = (
                f"{DATA_SUBDIR}/{symbol}/{tf}/imagined_latents.csv"
            )

    # If encoder used, patch encoder paths
    if new_config.get("encoder", {}).get("use_ssl_encoder", False):
        encoder_paths = {}
        for symbol, tfs in symbol_timeframes.items():
            encoder_paths[symbol] = {}
            for tf in tfs:
                encoder_paths[symbol][tf] = f"{SSL_SUBDIR}/{symbol}_{tf}_encoder.pth"
        new_config.setdefault("encoder", {})
        new_config["encoder"]["paths"] = encoder_paths

    return new_config


def generate_darwin_feedback_config(agent_id, elites_dir="Neuronova/models/evolutionary/elite_agents", graveyard_dir="Neuronova/models/evolutionary/graveyard"):
    """
    Generate a new configuration for agent_id based on stats from elite and graveyard configs.
    If no elite or graveyard configs exist, falls back to generate_fresh_config.
    """
    import glob
    import numpy as np
    
    elite_configs = []
    for path in glob.glob(os.path.join(elites_dir, "**", "config.yaml"), recursive=True):
        try:
            with open(path, "r") as f:
                elite_configs.append(yaml.safe_load(f))
        except Exception as e:
            info(f"⚠️ Error reading elite config {path}: {e}")
            
    graveyard_configs = []
    for path in glob.glob(os.path.join(graveyard_dir, "**", "config.yaml"), recursive=True):
        try:
            with open(path, "r") as f:
                graveyard_configs.append(yaml.safe_load(f))
        except Exception as e:
            info(f"⚠️ Error reading graveyard config {path}: {e}")
            
    if not elite_configs:
        info("🧬 No elite agents found. Generating fresh config as baseline.")
        return generate_fresh_config(agent_id)
        
    info(f"🧬 Found {len(elite_configs)} elites and {len(graveyard_configs)} graveyard agents to learn from.")
    
    # 1. Base the configuration template on a fresh config
    config = generate_fresh_config(agent_id)
    
    # Parameters to optimize:
    # (param_name, parent_key, bounds, is_int, options)
    params_to_opt = [
        ("lr", None, (1e-5, 1e-2), False, None),
        ("gamma", None, (0.90, 0.999), False, None),
        ("epochs", None, (5, 15), True, None),
        ("hidden_size", None, (32, 1024), True, [32, 64, 128, 256, 320, 512, 1024]),
        ("hold_penalty", "env", (-0.01, 0.0), False, None),
        ("tp_pct", "env", (0.005, 0.03), False, None),
        ("sl_pct", "env", (0.001, 0.01), False, None),
        ("batch_size", "ppo", (32, 256), True, [32, 64, 96, 128, 256]),
    ]
    
    def extract_val(cfg, param, parent_key):
        if parent_key is None:
            return cfg.get(param)
        elif parent_key == "env":
            return cfg.get("env", {}).get(param)
        elif parent_key == "ppo":
            return cfg.get("ppo", {}).get(param)
        return None

    def set_val(cfg, param, parent_key, value):
        if parent_key is None:
            cfg[param] = value
        elif parent_key == "env":
            cfg.setdefault("env", {})[param] = value
        elif parent_key == "ppo":
            cfg.setdefault("ppo", {})[param] = value

    for param, parent_key, bounds, is_int, options in params_to_opt:
        # Extract elite values
        elite_vals = [extract_val(c, param, parent_key) for c in elite_configs]
        elite_vals = [v for v in elite_vals if v is not None]
        
        # Extract graveyard values
        grave_vals = [extract_val(c, param, parent_key) for c in graveyard_configs]
        grave_vals = [v for v in grave_vals if v is not None]
        
        if not elite_vals:
            continue
            
        mu_elite = float(np.mean(elite_vals))
        sigma_elite = float(np.std(elite_vals)) if len(elite_vals) > 1 else mu_elite * 0.1
        if sigma_elite == 0:
            sigma_elite = abs(mu_elite) * 0.1 if mu_elite != 0 else 0.1
            
        # Sample value from Gaussian distribution centered on elites
        sampled_val = random.gauss(mu_elite, sigma_elite)
        
        # Shift away from graveyard mean if graveyard data is available
        if grave_vals:
            mu_grave = float(np.mean(grave_vals))
            shift_direction = 1.0 if mu_elite >= mu_grave else -1.0
            shift_amt = 1.5 * sigma_elite * random.uniform(0.5, 1.5)
            sampled_val += shift_direction * shift_amt
            
        # Enforce bounds
        sampled_val = max(bounds[0], min(bounds[1], sampled_val))
        
        if options:
            # Snap to closest allowed option
            sampled_val = min(options, key=lambda x: abs(x - sampled_val))
            
        if is_int:
            sampled_val = int(round(sampled_val))
            
        set_val(config, param, parent_key, sampled_val)
        info(f"🧬 Darwin Learning Parameter [{param}]: Elite Avg={mu_elite:.6f}, Graveyard Avg={np.mean(grave_vals) if grave_vals else 0.0:.6f} -> Sampled & Shifted={sampled_val}")
        
    # Sync top-level lr and epochs to PPO
    if "ppo" in config:
        config["ppo"]["epochs"] = config["epochs"]
        config["ppo"]["lr"] = config["lr"]
        
    return config


# === Meta Generator ===
def make_meta(agent_id):
    return {
        "id": agent_id,
        "type": AGENT_TYPE,
        "status": "pending",
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "path": f"{BASE_DIR}/{agent_id}".replace("\\", "/")
    }

# === Seed agent creator (uses same generator) ===
def create_seed_agents():
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(DATA_SUBDIR, exist_ok=True)
    os.makedirs(SSL_SUBDIR, exist_ok=True)
    os.makedirs(LOGS_SUBDIR, exist_ok=True)

    registry = {}

    for i in range(1, NUM_AGENTS + 1):
        agent_id = f"{AGENT_TYPE}_{i:06d}"
        agent_path = os.path.join(BASE_DIR, agent_id).replace("\\", "/")
        os.makedirs(agent_path, exist_ok=True)

        config = generate_fresh_config(agent_id)
        with open(f"{agent_path}/config.yaml", "w") as f:
            yaml.dump(config, f)

        meta = make_meta(agent_id)
        with open(f"{agent_path}/meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        registry[agent_id] = {
            "id": agent_id,
            "type": AGENT_TYPE,
            "score": 0.0,
            "status": "active",
            "path": agent_path,
            "created": meta["created"]
        }

        info(f"✅ Seed agent created: {agent_id}")

    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)

    info(f"🎉 Completed generation of {NUM_AGENTS} seed agents (pending training)")

if __name__ == "__main__":
    create_seed_agents()
