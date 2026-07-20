"""
🧬 Neuronova Royal Council Orchestrator
Trains all predictive council models for all symbols in the optimal order,
and recycles system and VRAM resources after each stage. Final execution is
handled by a rule-based walk-forward exit manager, not RL.

Usage:
    python Neuronova/models/train_all_models.py --symbols BTCUSDT ETHUSDT SOLUSDT AVAXUSDT DOGEUSDT BNBUSDT --interval 15m
"""

import subprocess
import sys
import time
import argparse
import gc
from pathlib import Path
import os

# We want torch to empty cache between subprocesses in the parent orchestrator too
try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

# === Royal Council Pipeline Stages ===
# Stage 1: Base tabular, classical, and deep forecasting specialists
BASE_MODELS = [
    ("Regime HMM",        ROOT / "market_intelligence" / "train_regime_hmm.py"),
    ("LGBM",              ROOT / "classical_ml" / "train_lgbm.py"),
    ("XGBoost",           ROOT / "classical_ml" / "train_xgb.py"),
    ("CatBoost",          ROOT / "classical_ml" / "train_catboost.py"),
    ("NODE",              ROOT / "classical_ml" / "train_node.py"),
    ("LSTM",              ROOT / "predictive_models" / "train_lstm.py"),
    ("Transformer",       ROOT / "predictive_models" / "train_transformer.py"),
    ("TFT",               ROOT / "predictive_models" / "train_tft.py"),
    ("TCN",               ROOT / "predictive_models" / "train_tcn.py"),
    ("NeuralODE",         ROOT / "predictive_models" / "train_neuralode_transformer.py"),
]

# Stage 2: Dreamer Base Agent and Evolutionary Darwin Council
DREAMER_MODEL = ("Dreamer PPO", ROOT / "dreamer" / "train_dreamer_agent.py")
DARWIN_MODEL  = ("Darwin Evolutionary", ROOT / "evolutionary" / "train_darwin.py")

# Stage 3: Meta-King Ensemble Aggregator (consumes all 13 prediction sets)
META_MODEL = ("Meta King Ensemble", ROOT / "train_meta_model.py")


def recycle_resources():
    """Trigger Python Garbage Collector and empty CUDA VRAM caches to maximize hardware stability."""
    print("🧹 [Parent Engine] Recycling local resources and clearing PyTorch CUDA cache...")
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_command_subprocess(cmd, name, script_path=None):
    """Run script in a completely isolated shell subprocess to guarantee zero cross-model VRAM leak."""
    t0 = time.time()
    env = os.environ.copy()
    
    # Safely inject PYTHONPATH so local relative imports (like ssl_dataset) succeed
    paths_to_add = [str(ROOT.parent)]
    if script_path:
        paths_to_add.append(str(Path(script_path).parent))
    env["PYTHONPATH"] = ":".join(paths_to_add) + ":" + env.get("PYTHONPATH", "")

    try:
        subprocess.run(cmd, check=True, env=env)
        elapsed = time.time() - t0
        print(f"  ✅ {name} completed in {elapsed/60:.1f} minutes.")
        return True
    except KeyboardInterrupt:
        print(f"\n  🛑 Orchestrator training cycle halted by user at {name}. Exiting.")
        sys.exit(130)
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ {name} FAILED after {elapsed/60:.1f} minutes — exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"  ❌ {name} ERROR: {e}")
        return False
    finally:
        recycle_resources()


def run_ssl_encoder(symbol, interval, neuronova_root):
    """Pre-train the SSL Encoder before LSTM + Transformer models consume it."""
    script = ROOT / "representation_learning" / "train_ssl_encoder.py"
    if not script.exists():
        print(f"  ⚠️ Skipping SSL Encoder — {script.name} not found.")
        return False

    input_path  = str(Path(neuronova_root) / "data" / symbol / interval / "labeled_elite.parquet")
    # Exact path matched to what dreamer_config.yaml expects
    output_path = str(Path(neuronova_root) / "models" / "trained" / "ssl" / f"{symbol}_{interval}_encoder.pth")
    config_path = str(Path(neuronova_root) / "config" / "dreamer_config.yaml")

    # Ensure output directory exists before training
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cmd = [
        PYTHON, str(script),
        "--symbol",    symbol,
        "--timeframe", interval,
        "--input",     input_path,
        "--output",    output_path,
        "--config",    config_path,
    ]
    print(f"\n{'='*60}")
    print(f"  🔐 SSL Encoder | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, "SSL Encoder", script_path=script)


def run_council_member(name, script, symbol, interval, trials=8, splits=3):
    """Train a base predictive/classical council member."""
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbols", symbol, "--interval", interval]
    if name != "Regime HMM":
        cmd.extend(["--trials", str(trials), "--splits", str(splits)])
        
    if "predictive_models" in str(script):
        cmd.extend(["--seq_len", "96"])
    print(f"\n{'='*60}")
    print(f"  🧬 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name, script_path=script)


def run_world_model():
    """Train World Model (Global across all symbols in config)."""
    script = ROOT / "dreamer" / "train_world_model.py"
    if not script.exists():
        print(f"  ⚠️ Skipping World Model — {script.name} not found.")
        return False
    cmd = [PYTHON, str(script)]
    print(f"\n{'='*60}")
    print(f"  🌍 World Model | Global (Config Driven)")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")
    return run_command_subprocess(cmd, "World Model", script_path=script)


def run_simulate_imagination():
    """Run simulate_imagination.py to generate imagined latents for Dreamer."""
    script = ROOT / "dreamer" / "simulate_imagination.py"
    if not script.exists():
        print(f"  ⚠️ Skipping Imagination — {script.name} not found.")
        return False
    cmd = [PYTHON, str(script)]
    print(f"\n{'='*60}")
    print(f"  🌌 Simulate Imagination | Global (Config Driven)")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")
    return run_command_subprocess(cmd, "Simulate Imagination", script_path=script)


def run_dreamer():
    """Train the offline Dreamer PPO policy (Global across all symbols in config)."""
    name, script = DREAMER_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script)]
    print(f"\n{'='*60}")
    print(f"  🧠 {name} | Global (Config Driven)")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name, script_path=script)


def run_darwin(symbol, interval):
    """Train the evolutionary Darwin council and move losers to graveyard."""
    name, script = DARWIN_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbol", symbol, "--interval", interval]
    print(f"\n{'='*60}")
    print(f"  🧬 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name, script_path=script)


def run_meta_king(symbol, interval, splits=3):
    """Train the Royal Meta King consensus aggregator."""
    name, script = META_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbols", symbol, "--interval", interval, "--trials", "15", "--splits", str(splits)]
    print(f"\n{'='*60}")
    print(f"  👑 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name, script_path=script)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuronova Royal Council Master Orchestrator")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--skip_ssl", action="store_true", help="Skip SSL pretraining")
    parser.add_argument("--trials", type=int, default=10, help="Number of HPO trials per specialist")
    parser.add_argument("--splits", type=int, default=2, help="Number of CV splits for ensembling")
    parser.add_argument("--predictive_only", action="store_true", help="Train ONLY predictive base models and meta-model (no RL/Darwin)")
    args = parser.parse_args()

    NEURONOVA_ROOT = str(ROOT.parent)
    total_start = time.time()
    results = {}
    for sym in args.symbols:
        results[sym] = {}

    # === PHASE 0: Representation SSL pretraining ===
    print(f"\n{'#'*70}")
    print(f"🧬 GLOBAL PIPELINE: PHASE 0 - SSL ENCODERS")
    print(f"{'#'*70}")
    for symbol in args.symbols:
        if not args.skip_ssl:
            ok = run_ssl_encoder(symbol, args.interval, NEURONOVA_ROOT)
            results[symbol]["SSL Encoder"] = "✅" if ok else "❌"
        else:
            results[symbol]["SSL Encoder"] = "⏩ skipped"

    # === PHASE 1: GLOBAL RUNS (Not per-symbol) ===
    print(f"\n{'#'*70}")
    print(f"🧠 GLOBAL PIPELINE: PHASE 1 - WORLD MODEL & DREAMER PPO")
    print(f"{'#'*70}")
    
    if not args.predictive_only:
        ok_wm = run_world_model()
        ok_imagination = run_simulate_imagination()
        ok_dreamer = run_dreamer()
        global_results = {
            "World Model": "✅" if ok_wm else "❌",
            "Simulate Imagination": "✅" if ok_imagination else "❌",
            "Dreamer PPO": "✅" if ok_dreamer else "❌"
        }
    else:
        global_results = {
            "World Model": "⏩ skipped",
            "Simulate Imagination": "⏩ skipped",
            "Dreamer PPO": "⏩ skipped"
        }

    # === PHASE 2: SYMBOL RUNS ===
    for symbol in args.symbols:
        print(f"\n{'#'*70}")
        print(f"👑 MASTER PIPELINE STARTING FOR {symbol} ({args.interval})")
        print(f"{'#'*70}")

        # --- Base tabular, classical and deep forecast models ---
        for name, script in BASE_MODELS:
            ok = run_council_member(name, script, symbol, args.interval, trials=args.trials, splits=args.splits)
            results[symbol][name] = "✅" if ok else "❌"

        # --- Train Darwin evolutionary council ---
        if not args.predictive_only:
            ok_darwin = run_darwin(symbol, args.interval)
            results[symbol]["Darwin Evolutionary"] = "✅" if ok_darwin else "❌"
        else:
            results[symbol]["Darwin Evolutionary"] = "⏩ skipped"

        # --- Train Royal Meta King Consensus Aggregator ---
        ok_meta = run_meta_king(symbol, args.interval, splits=args.splits)
        results[symbol]["Meta King Ensemble"] = "✅" if ok_meta else "❌"

    # === Orchestrator Summary ===
    total_elapsed = time.time() - total_start
    print(f"\n\n{'='*70}")
    print(f"👑 NEURONOVA MASTER COUNCIL TRAINING CYCLE COMPLETE — {total_elapsed/60:.1f} min total")
    print(f"{'='*70}")

    print(f"\nGLOBAL PIPELINE:")
    for model_name, status in global_results.items():
        print(f"  {status} {model_name}")

    for symbol, model_results in results.items():
        print(f"\n{symbol}:")
        for model_name, status in model_results.items():
            print(f"  {status} {model_name}")

    print(f"\n{'='*70}\n")
