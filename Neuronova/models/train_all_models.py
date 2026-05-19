"""
🧬 Neuronova Royal Council Orchestrator
Trains all predictive council models for all symbols in the optimal order,
recycles system and VRAM resources after each stage, and runs RL as the final
Execution Executive utilizing the Meta-King's consensus signal features.

Usage:
    python Neuronova/models/train_all_models.py --symbols BTCUSDT ETHUSDT --interval 15m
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
    ("NGBoost",           ROOT / "classical_ml" / "train_ngboost.py"),
    ("TabNet",            ROOT / "classical_ml" / "train_tabnet.py"),
    ("LSTM",              ROOT / "predictive_models" / "train_lstm.py"),
    ("Transformer",       ROOT / "predictive_models" / "train_transformer.py"),
    ("Neural ODE",        ROOT / "predictive_models" / "train_neuralode_transformer.py"),
    ("TFT",               ROOT / "predictive_models" / "train_tft.py"),
]

# Stage 2: Dreamer Base Agent and Evolutionary Darwin Council
DREAMER_MODEL = ("Dreamer PPO", ROOT / "dreamer" / "train_dreamer_agent.py")
DARWIN_MODEL  = ("Darwin Evolutionary", ROOT / "evolutionary" / "train_darwin.py")

# Stage 3: Meta-King Ensemble Aggregator (consumes all 16 prediction sets)
META_MODEL = ("Meta King Ensemble", ROOT / "train_meta_model.py")

# Stage 4: RL Execution Executive (final online optimizer leveraging Meta-King signals)
RL_EXEC_MODEL = ("RL Execution Executive", ROOT / "market_intelligence" / "rl" / "train_ppo_agent.py")


def recycle_resources():
    """Trigger Python Garbage Collector and empty CUDA VRAM caches to maximize hardware stability."""
    print("🧹 [Parent Engine] Recycling local resources and clearing PyTorch CUDA cache...")
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_command_subprocess(cmd, name):
    """Run script in a completely isolated shell subprocess to guarantee zero cross-model VRAM leak."""
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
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

    input_path  = str(Path(neuronova_root) / "data" / symbol / interval / "indicators_mtf.parquet")
    output_path = str(Path(neuronova_root) / "models" / "trained" / "ssl" / f"{symbol}_{interval}_encoder.pth")
    config_path = str(Path(neuronova_root) / "config" / "dreamer_config.yaml")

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

    return run_command_subprocess(cmd, "SSL Encoder")


def run_council_member(name, script, symbol, interval):
    """Train a base predictive/classical council member."""
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbols", symbol, "--interval", interval]
    print(f"\n{'='*60}")
    print(f"  🧬 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name)


def run_dreamer(symbol, interval):
    """Train the offline Dreamer PPO policy."""
    name, script = DREAMER_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script)]
    print(f"\n{'='*60}")
    print(f"  🧠 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name)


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

    return run_command_subprocess(cmd, name)


def run_meta_king(symbol, interval):
    """Train the Royal Meta King consensus aggregator."""
    name, script = META_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbols", symbol, "--interval", interval]
    print(f"\n{'='*60}")
    print(f"  👑 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name)


def run_rl_executive(symbol, interval):
    """Train the final PPO RL execution executive utilizing Meta-King outputs."""
    name, script = RL_EXEC_MODEL
    if not script.exists():
        print(f"  ⚠️ Skipping {name} — {script.name} not found.")
        return False

    cmd = [PYTHON, str(script), "--symbol", symbol]
    print(f"\n{'='*60}")
    print(f"  🤖 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    return run_command_subprocess(cmd, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuronova Royal Council Master Orchestrator")
    parser.add_argument("--symbols", nargs="+", default=["ETHUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--skip_ssl", action="store_true", help="Skip SSL pretraining")
    args = parser.parse_args()

    NEURONOVA_ROOT = str(ROOT.parent)
    total_start = time.time()
    results = {}

    for symbol in args.symbols:
        results[symbol] = {}
        print(f"\n{'#'*70}")
        print(f"👑 MASTER PIPELINE STARTING FOR {symbol} ({args.interval})")
        print(f"{'#'*70}")

        # --- Phase 0: Representation SSL pretraining ---
        if not args.skip_ssl:
            ok = run_ssl_encoder(symbol, args.interval, NEURONOVA_ROOT)
            results[symbol]["SSL Encoder"] = "✅" if ok else "❌"
        else:
            results[symbol]["SSL Encoder"] = "⏩ skipped"

        # --- Phase 1: Train tabular, classical and deep forecast models ---
        for name, script in BASE_MODELS:
            ok = run_council_member(name, script, symbol, args.interval)
            results[symbol][name] = "✅" if ok else "❌"

        # --- Phase 2: Train Dreamer and Darwin evolutionary council ---
        ok_dreamer = run_dreamer(symbol, args.interval)
        results[symbol]["Dreamer PPO"] = "✅" if ok_dreamer else "❌"

        ok_darwin = run_darwin(symbol, args.interval)
        results[symbol]["Darwin Evolutionary"] = "✅" if ok_darwin else "❌"

        # --- Phase 3: Train Royal Meta King Consensus Aggregator ---
        ok_meta = run_meta_king(symbol, args.interval)
        results[symbol]["Meta King Ensemble"] = "✅" if ok_meta else "❌"

        # --- Phase 4: Train RL Execution Executive with Meta-King features ---
        ok_rl = run_rl_executive(symbol, args.interval)
        results[symbol]["RL Execution Executive"] = "✅" if ok_rl else "❌"

    # === Orchestrator Summary ===
    total_elapsed = time.time() - total_start
    print(f"\n\n{'='*70}")
    print(f"👑 NEURONOVA MASTER COUNCIL TRAINING CYCLE COMPLETE — {total_elapsed/60:.1f} min total")
    print(f"{'='*70}")

    for symbol, model_results in results.items():
        print(f"\n{symbol}:")
        for model_name, status in model_results.items():
            print(f"  {status} {model_name}")

    print(f"\n{'='*70}\n")
