import os
import time
from datetime import datetime
import concurrent.futures
import subprocess
from darwin_loop import run_darwin_loop
from population_manager import load_population

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.logger import info

# === Constants ===
SLEEP_INTERVAL = 3600  # seconds between continuous cycles
TRAIN_SCRIPT = "Neuronova/models/evolutionary/train_agent_worker.py"
MAX_PARALLEL_TRAINING = 4  # Tune based on system capability

# === Identify Newly Mutated Agents ===
def get_new_mutants(old_ids):
    population, _ = load_population()
    return [a["id"] for a in population if a["id"] not in old_ids]

# === Train Mutants in Parallel ===
def train_one_mutant(agent_id):
    try:
        info(f"🎯 Training new agent: {agent_id}")
        subprocess.run([sys.executable, TRAIN_SCRIPT, agent_id], check=True)
    except subprocess.CalledProcessError as e:
        info(f"❌ Training failed for {agent_id}: {e}")

def run_training_on_mutants(agent_ids):
    if not agent_ids:
        info("🟡 No new agents to train this cycle.")
        return

    info(f"🚀 Starting parallel training for {len(agent_ids)} agents...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_PARALLEL_TRAINING) as executor:
        executor.map(train_one_mutant, agent_ids)

    info(f"✅ Parallel training for {len(agent_ids)} agents complete.")

# === Single Darwin Cycle ===
def run_cycle_once():
    t0 = time.time()
    info("🚀 Starting Darwin Evolution Cycle")

    # Step 1: Capture current population IDs
    population, _ = load_population()
    old_ids = [a["id"] for a in population]

    # Step 2: Run prune + mutate step
    run_darwin_loop()

    # Step 3: Check for new agents
    new_mutants = get_new_mutants(old_ids)
    # info(f"🧬 New agents created: {new_mutants}")

    # Step 4: Train new agents (parallel)
    # run_training_on_mutants(new_mutants)

    elapsed = round(time.time() - t0, 2)
    info(f"✅ Darwin cycle complete in {elapsed} seconds.")

# === Entry Point ===
def main(forever=False):
    os.makedirs("logs", exist_ok=True)
    while True:
        run_cycle_once()
        if not forever:
            break
        info(f"⏱️ Sleeping {SLEEP_INTERVAL} seconds before next cycle...")
        time.sleep(SLEEP_INTERVAL)

if __name__ == "__main__":
    main(forever=False)  # Set True for continuous evolution
