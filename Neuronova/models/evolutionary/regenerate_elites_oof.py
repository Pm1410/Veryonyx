import os
import sys
import pandas as pd
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.evolutionary.train_darwin import generate_rl_oof_preds
from utils.logger import info, error

ROOT = "Neuronova"
ELITE_DIR = os.path.join(ROOT, "models/evolutionary/elite_agents")
SOFT_PRED_DIR = os.path.join(ROOT, "data/processed")

def process_single_agent(args_tuple):
    symbol, agent, policy_path, out_path, rank = args_tuple
    torch.set_num_threads(1)
    
    info(f"🧬 [Worker] Regenerating OOF for {symbol} {agent} -> {out_path}...")
    try:
        from models.reinforcement_learning.generate_rl_input import load_rl_input_data
        symbols = [symbol] + [s for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"] if s != symbol]
        df_dict = load_rl_input_data(symbols=symbols, timeframes=["15m"])
        
        generate_rl_oof_preds(
            policy_path=policy_path,
            encoder_path=None,
            df_dict=df_dict,
            symbol=symbol,
            interval="15m",
            out_path=out_path,
            model_name=f"darwin_{rank}"
        )
        info(f"✅ [Worker] Successfully regenerated {symbol} {agent}!")
        return True
    except Exception as e:
        error(f"❌ [Worker] Failed to regenerate {symbol} {agent}: {e}")
        return False

def regenerate_all():
    if not os.path.exists(ELITE_DIR):
        error(f"Elite directory not found: {ELITE_DIR}")
        return

    symbols = [s for s in os.listdir(ELITE_DIR) if os.path.isdir(os.path.join(ELITE_DIR, s))]
    info(f"Regenerating OOF predictions in parallel for symbols: {symbols}")

    tasks = []
    for symbol in symbols:
        symbol_dir = os.path.join(ELITE_DIR, symbol)
        agents = sorted([a for a in os.listdir(symbol_dir) if os.path.isdir(os.path.join(symbol_dir, a))])
        
        for agent in agents:
            if not agent.startswith("darwin_"):
                continue
                
            rank = agent.split("_")[1]
            agent_path = os.path.join(symbol_dir, agent)
            policy_path = os.path.join(agent_path, "ppo_policy.pth")
            
            if not os.path.exists(policy_path):
                continue
                
            interval = "15m"
            out_dir = os.path.join(SOFT_PRED_DIR, symbol, interval, "soft_preds")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"darwin_{rank}_oof.parquet")
            
            tasks.append((symbol, agent, policy_path, out_path, rank))

    # Run in parallel with max 4 workers to saturate CPU without overwhelming it
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_single_agent, tasks))
    
    info(f"🎉 Completed parallel regeneration! Success rate: {sum(results)}/{len(results)}")

if __name__ == "__main__":
    regenerate_all()
