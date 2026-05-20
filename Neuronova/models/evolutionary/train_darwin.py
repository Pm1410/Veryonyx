# === models/evolutionary/train_darwin.py ===
import os
import sys
import json
import shutil
import logging
import torch
import numpy as np
import pandas as pd
from datetime import datetime

# === Setup Paths ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

sys.path.insert(0, os.path.join(PROJECT_ROOT, "Neuronova"))

from utils.logger import info, logger as _log
from models.evolutionary.population_manager import load_population, load_registry, save_registry, kill_agent
from models.evolutionary.train_agent_worker import train_agent_from_config
from models.evolutionary.evaluate_darwin_agent import evaluate_darwin_agent
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from models.ssl_encoder import load_ssl_encoder, FusionEncoder
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv

import multiprocessing as mp
import multiprocessing.pool

class NoDaemonProcess(mp.Process):
    @property
    def daemon(self):
        return False
    @daemon.setter
    def daemon(self, value):
        pass

class NoDaemonPool(mp.pool.Pool):
    def __init__(self, *args, **keywordParameters):
        self._ctx = keywordParameters.get('context', mp.get_context('spawn'))
        keywordParameters['context'] = self._ctx
        super(NoDaemonPool, self).__init__(*args, **keywordParameters)

    def Process(self, *args, **kwds):
        proc = super(NoDaemonPool, self).Process(*args, **kwds)
        proc.__class__ = NoDaemonProcess
        return proc

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🧬 %(levelname)s: %(message)s')

# === Constants ===
ELITE_DIR = "Neuronova/models/evolutionary/elite_agents"
GRAVEYARD_DIR = "Neuronova/models/evolutionary/graveyard"
MODELS_DIR = "Neuronova/models_trained"

def train_single_agent(args):
    aid, i = args
    info(f"🧬 [Agent {i+1}/10] Training Evolutionary Organism: {aid} (Parallel Process)")
    try:
        train_agent_from_config(aid)
        
        # Empty PyTorch CUDA Cache to protect VRAM between models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return (aid, True)
    except Exception as e:
        _log.error(f"❌ Failed training agent {aid}: {e}")
        return (aid, False)

def generate_rl_oof_preds(policy_path, encoder_path, df_dict, symbol, interval, out_csv_path, model_name):
    """
    Generates Out-Of-Fold predictions for the PPO agent policy and saves them to a CSV.
    Uses FusionEncoder to match the trained policy dimensions.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load full 3-symbol dictionary matching model training data structure
    from models.reinforcement_learning.evaluate_rl_agent import load_df_dict as rl_load_df_dict
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    full_df_dict = rl_load_df_dict(symbols, [interval])
    
    # 2. Load imagined data per symbol
    imagined_data = {}
    for sym in symbols:
        imagined_data[sym] = {}
        latent_path = f"Neuronova/data/{sym}/{interval}/imagined_latents.csv"
        if not os.path.exists(latent_path):
            latent_path = f"data/{sym}/{interval}/imagined_latents.csv"
        if os.path.exists(latent_path):
            df_lat = pd.read_csv(latent_path)
            df_lat = df_lat.select_dtypes(include=[np.number])
            imagined_data[sym][interval] = df_lat.values.astype(np.float32)
        else:
            imagined_data[sym][interval] = np.zeros((10000, 129), dtype=np.float32)

    # 3. Initialize Multi-Symbol Env
    env = MultiTFMultiSymbolEnv(
        df_dict=full_df_dict,
        imagined_data=imagined_data,
        symbols=symbols,
        interval=interval,
        inference_mode=True,
        reward_shaping=False,
        fusion_mode=True,
        use_encoder=False
    )
    
    # 4. Calculate input dimension dynamically and load FusionEncoder
    first_sym = symbols[0]
    real_feature_dim = full_df_dict[first_sym][interval].shape[1] * 32
    imagined_dim = imagined_data[first_sym][interval].shape[1]
    total_input_dim = (real_feature_dim + imagined_dim) * len(symbols)
    
    fusion_encoder = FusionEncoder(input_dim=total_input_dim).to(device)
    fusion_path = "Neuronova/models/trained/fusion_encoder_weights.pth"
    if os.path.exists(fusion_path):
        fusion_encoder.load_state_dict(torch.load(fusion_path, map_location=device))
    fusion_encoder.eval()
    
    # Load policy
    policy = DreamerPPOPolicy(obs_dim=22, action_dim=3).to(device)
    policy.load_state_dict(torch.load(policy_path, map_location=device))
    policy.eval()
    
    obs, _ = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
        
    done = False
    records = []
    
    while not done:
        idx = env.indices[symbol]
        tf = interval
        df_raw = full_df_dict[symbol][tf]
        ts = df_raw.iloc[idx]["timestamp"] if "timestamp" in df_raw.columns else df_raw.index[idx]
        
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            latent = fusion_encoder(obs_tensor)
            logits = policy(latent)
            
        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        
        records.append({
            "timestamp": ts,
            "prob_down": float(probs[1]),
            "prob_neutral": float(probs[2]),
            "prob_up": float(probs[0]),
            "model": model_name
        })
        
        # Step env
        step_result = env.step(2)
        if len(step_result) == 5:
            obs, _, done, _, _ = step_result
        else:
            obs, _, done, _ = step_result
        if isinstance(obs, tuple):
            obs = obs[0]
            
    df_preds = pd.DataFrame(records)
    df_preds["timestamp"] = pd.to_datetime(df_preds["timestamp"])
    df_preds.to_csv(out_csv_path, index=False)
    info(f"🧬 Exported OOF predictions for {model_name} to {out_csv_path}")

def run_darwin_evolution(symbol="ETHUSDT", interval="15m"):
    info(f"🧬 Starting Evolutionary Darwin Loop for {symbol}_{interval}...")
    
    # 1. Load active population
    from models.evolutionary.population_manager import add_new_agents
    population, registry = load_population()
    active_agents = [a for a in population if registry.get(a["id"], {}).get("status") == "active"]
    
    if len(active_agents) < 10:
        needed = 10 - len(active_agents)
        info(f"⚠️ Active population only has {len(active_agents)} agents. Generating {needed} new agents using Darwin parameter selection...")
        add_new_agents(needed)
        population, registry = load_population()
        active_agents = [a for a in population if registry.get(a["id"], {}).get("status") == "active"]
        
    # Select exactly 10 agents
    target_agents = active_agents[:10]
    info(f"🎯 Selected 10 Darwin candidate agents for this generation: {[a['id'] for a in target_agents]}")
    
    # Identify which agents actually need training (elites preserved vs newly added)
    agents_to_train = []
    elites_preserved = []
    
    for agent in target_agents:
        aid = agent["id"]
        policy_path = os.path.join(MODELS_DIR, aid, "ppo_policy.pth")
        if os.path.exists(policy_path):
            elites_preserved.append(aid)
        else:
            agents_to_train.append(aid)
            
    info(f"🌟 Preserving {len(elites_preserved)} elite agents as-is (weights loaded without retraining): {elites_preserved}")
    info(f"🚀 Newly spawned agents requiring training ({len(agents_to_train)}): {agents_to_train}")
    
    # 2. Train newly spawned agents sequentially (to protect GPU VRAM)
    if agents_to_train:
        info("🚀 Training newly spawned Evolutionary candidates sequentially to prevent GPU OOM...")
        for i, aid in enumerate(agents_to_train):
            train_single_agent((aid, i))
            
    # 3. Evaluate sequentially, one-by-one to avoid concurrent evaluation load
    info("📊 Sequential evaluation of all 10 Evolutionary candidates started...")
    trained_metrics = []
    for i, agent in enumerate(target_agents):
        aid = agent["id"]
        info(f"📊 [Agent {i+1}/10] Evaluating Evolutionary Organism sequentially: {aid}")
        try:
            # Empty PyTorch CUDA Cache to protect VRAM between models
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            config_path = os.path.join(MODELS_DIR, aid, "config.yaml")
            eval_metrics = evaluate_darwin_agent(config_path)
            score = eval_metrics.get("darwin_score", 0.0)
            info(f"📊 Evaluated {aid} -> Darwin Score: {score:.4f}")
            trained_metrics.append((aid, score, eval_metrics))
        except Exception as e:
            _log.error(f"❌ Failed evaluating agent {aid}: {e}")
            trained_metrics.append((aid, -999.0, {"error": str(e)}))
            
    # 3b. Sort by Darwin Score descending
    trained_metrics.sort(key=lambda x: x[1], reverse=True)
    
    info("\n👑 --- Generation Ranking Results ---")
    for rank, (aid, score, _) in enumerate(trained_metrics):
        info(f"Rank {rank+1}: {aid} | Score: {score:.4f}")
        
    # 4. Extract Top 5 Elites & 5 Graveyard candidates
    elites = trained_metrics[:5]
    graveyard_candidates = trained_metrics[5:]
    
    # 5. Process Elites
    os.makedirs(ELITE_DIR, exist_ok=True)
    
    # Pre-load data for soft preds to speed up
    df_dict = {
        symbol: {
            interval: pd.read_parquet(f"Neuronova/data/{symbol}/{interval}/labeled.parquet")
        }
    }
    encoder_path = f"Neuronova/models/trained/ssl/{symbol}_{interval}_encoder.pth"
    
    for rank, (aid, score, metrics) in enumerate(elites):
        info(f"🌟 Elite Candidate {rank+1}/5: {aid} (Score: {score:.4f})")
        src_path = os.path.join(MODELS_DIR, aid)
        dst_path = os.path.join(ELITE_DIR, symbol, f"darwin_{rank}")
        
        # Copy to elite folder
        if os.path.exists(dst_path):
            shutil.rmtree(dst_path)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.copytree(src_path, dst_path)
        info(f"✨ Saved Elite {aid} files to {dst_path}")
        
        # Update registry status
        registry[aid]["status"] = "active"
        registry[aid]["score"] = score
        
        # Save soft prediction OOF file
        soft_pred_dir = f"Neuronova/data/processed/{symbol}/{interval}/soft_preds"
        os.makedirs(soft_pred_dir, exist_ok=True)
        out_csv = f"{soft_pred_dir}/darwin_{rank}_oof.csv"
        policy_path = os.path.join(dst_path, "ppo_policy.pth")
        
        if os.path.exists(policy_path):
            generate_rl_oof_preds(
                policy_path=policy_path,
                encoder_path=encoder_path,
                df_dict=df_dict,
                symbol=symbol,
                interval=interval,
                out_csv_path=out_csv,
                model_name=f"darwin_{rank}"
            )
        else:
            _log.warning(f"⚠️ PPO policy not found for elite {aid} at {policy_path}!")
            
    # 6. Process Graveyard
    os.makedirs(GRAVEYARD_DIR, exist_ok=True)
    for aid, score, metrics in graveyard_candidates:
        info(f"☠️ Graveyard Candidate: {aid} (Score: {score:.4f})")
        src_path = os.path.join(MODELS_DIR, aid)
        dst_path = os.path.join(GRAVEYARD_DIR, aid)
        
        # Save performance metrics to JSON in model directory before moving
        metrics_json = os.path.join(src_path, "performance_metrics.json")
        with open(metrics_json, "w") as f:
            json.dump(metrics, f, indent=2)
            
        # Move to graveyard
        if os.path.exists(dst_path):
            shutil.rmtree(dst_path)
        if os.path.exists(src_path):
            shutil.move(src_path, dst_path)
            info(f"☠️ Moved {aid} to Graveyard: {dst_path}")
            
        # Update population manager status
        registry[aid]["status"] = "graveyard"
        registry[aid]["score"] = score
        
    save_registry(registry)
    info("🧬 Darwin evolutionary select-and-graveyard execution completed successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="ETHUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    args = parser.parse_args()
    
    run_darwin_evolution(symbol=args.symbol, interval=args.interval)
