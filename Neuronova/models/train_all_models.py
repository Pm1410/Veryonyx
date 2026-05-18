"""
🧬 Neuronova Full Ecosystem Trainer
Trains all models for all symbols in the optimal order (fastest-first),
then trains the Meta King last once all OOF predictions are ready.

Usage:
    python models/train_all_models.py
    python models/train_all_models.py --symbols BTCUSDT ETHUSDT --interval 15m
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

# === Training Pipeline (ordered fastest → slowest) ===
# Meta King MUST be last — it reads OOF outputs from all base models.

# Tabular + sequence models (standard --symbols / --interval CLI)
BASE_MODELS = [
    ("Regime HMM",        ROOT / "market_intelligence" / "train_regime_hmm.py"),
    ("LGBM",              ROOT / "classical_ml" / "train_lgbm.py"),
    ("XGBoost",           ROOT / "classical_ml" / "train_xgb.py"),
    ("CatBoost",          ROOT / "classical_ml" / "train_catboost.py"),
    ("NGBoost",           ROOT / "classical_ml" / "train_ngboost.py"),
    # ("MiniRocket",      ROOT / "classical_ml" / "train_minirocket.py"),
    ("TabNet",            ROOT / "classical_ml" / "train_tabnet.py"),
    ("LSTM",              ROOT / "predictive_models" / "train_lstm.py"),
    ("Transformer",       ROOT / "predictive_models" / "train_transformer.py"),
    ("Neural ODE",        ROOT / "predictive_models" / "train_neuralode_transformer.py"),
    ("TFT",               ROOT / "predictive_models" / "train_tft.py"),
]

META_MODEL = ("Meta King", ROOT / "train_meta_model.py")

# RL agent lives in market_intelligence/rl/ with its own entry-point signature
RL_TRAIN_SCRIPT   = ROOT / "market_intelligence" / "rl" / "train_ppo_agent.py"
RL_SOFTPRED_SCRIPT = ROOT.parent / "recreate_soft_preds_rl.py"


def run_model(name, script, symbol, interval):
    """Run a single training script for one symbol (standard --symbols/--interval CLI)."""
    if not script.exists():
        print(f"  ⚠️  Skipping {name} — {script.name} not found")
        return False

    cmd = [PYTHON, str(script), "--symbols", symbol, "--interval", interval]
    print(f"\n{'='*60}")
    print(f"  🧬 {name} | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        print(f"  ✅ {name} done in {elapsed/60:.1f} min")
        return True
    except KeyboardInterrupt:
        print(f"\n  🛑 Training interrupted by user at {name}. Exiting orchestrator.")
        sys.exit(130)
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ {name} FAILED after {elapsed/60:.1f} min — exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"  ❌ {name} ERROR: {e}")
        return False


def run_rl_agent(symbol, interval):
    """Train the PPO RL agent for a single symbol."""
    if not RL_TRAIN_SCRIPT.exists():
        print(f"  ⚠️  Skipping RL Agent — train_ppo_agent.py not found")
        return False

    cmd = [PYTHON, str(RL_TRAIN_SCRIPT), "--symbol", symbol]
    print(f"\n{'='*60}")
    print(f"  🤖 RL PPO Agent | {symbol} {interval}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        print(f"  ✅ RL Agent done in {elapsed/60:.1f} min")
        return True
    except KeyboardInterrupt:
        print(f"\n  🛑 RL Training interrupted by user. Exiting.")
        sys.exit(130)
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ RL Agent FAILED after {elapsed/60:.1f} min — exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"  ❌ RL Agent ERROR: {e}")
        return False


def run_rl_soft_preds(symbol):
    """Generate RL soft-pred CSV for the Meta-King after PPO training."""
    if not RL_SOFTPRED_SCRIPT.exists():
        print(f"  ⚠️  Skipping RL soft-preds — recreate_soft_preds_rl.py not found")
        return False

    cmd = [PYTHON, str(RL_SOFTPRED_SCRIPT), "--symbol", symbol]
    print(f"\n{'='*60}")
    print(f"  📊 RL Soft-Preds | {symbol}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")

    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        print(f"  ✅ RL Soft-Preds done in {elapsed/60:.1f} min")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ RL Soft-Preds FAILED — exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"  ❌ RL Soft-Preds ERROR: {e}")
        return False


def run_ssl_encoder(symbol, interval, neuronova_root):
    """
    Run train_ssl_encoder.py with its unique CLI signature.
    It expects: --symbol, --timeframe, --input <mtf_parquet>, --output <npy_path>, --config <yaml>
    """
    script = ROOT / "representation_learning" / "train_ssl_encoder.py"
    if not script.exists():
        print(f"  ⚠️  Skipping SSL Encoder — train_ssl_encoder.py not found")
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

    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        print(f"  ✅ SSL Encoder done in {elapsed/60:.1f} min")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ SSL Encoder FAILED after {elapsed/60:.1f} min — exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"  ❌ SSL Encoder ERROR: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train all Neuronova models")
    parser.add_argument("--symbols", nargs="+", default=[ "SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--skip_ssl", action="store_true",
                        help="Skip SSL encoder pretraining (if .npy files already exist)")
    args = parser.parse_args()

    # Resolve neuronova project root for SSL encoder paths
    NEURONOVA_ROOT = str(ROOT.parent)

    total_start = time.time()
    results = {}

    # === Phase 0: SSL Encoder pretraining (MUST run before LSTM + Transformer) ===
    if not args.skip_ssl:
        print(f"\n{'#'*60}")
        print(f"  🔐 PHASE 0: SSL ENCODER PRETRAINING")
        print(f"{'#'*60}")
        for symbol in args.symbols:
            ok = run_ssl_encoder(symbol, args.interval, NEURONOVA_ROOT)
            results.setdefault(symbol, {})["SSL Encoder"] = "✅" if ok else "❌"
    else:
        print("  ⏩ Skipping SSL encoder (--skip_ssl flag set)")
        for symbol in args.symbols:
            results.setdefault(symbol, {})["SSL Encoder"] = "⏩ skipped"

    # === Phase 1: Train all base models per symbol ===
    for symbol in args.symbols:
        print(f"\n{'#'*60}")
        print(f"  🚀 SYMBOL: {symbol} | INTERVAL: {args.interval}")
        print(f"{'#'*60}")

        for name, script in BASE_MODELS:
            ok = run_model(name, script, symbol, args.interval)
            results[symbol][name] = "✅" if ok else "❌"

    # === Phase 1.5: Train RL Agent per symbol + generate soft-preds ===
    print(f"\n{'#'*60}")
    print(f"  🤖 PHASE 1.5: RL AGENT TRAINING + SOFT-PRED GENERATION")
    print(f"{'#'*60}")
    for symbol in args.symbols:
        ok_train = run_rl_agent(symbol, args.interval)
        results[symbol]["RL Agent (Train)"] = "✅" if ok_train else "❌"
        if ok_train:
            ok_preds = run_rl_soft_preds(symbol)
            results[symbol]["RL Agent (Soft-Preds)"] = "✅" if ok_preds else "❌"
        else:
            results[symbol]["RL Agent (Soft-Preds)"] = "⏩ skipped (train failed)"

    # === Phase 2: Train Meta King (needs all OOF outputs) ===
    print(f"\n{'#'*60}")
    print(f"  👑 TRAINING META KING — Final Aggregator")
    print(f"{'#'*60}")

    for symbol in args.symbols:
        name, script = META_MODEL
        ok = run_model(name, script, symbol, args.interval)
        results[symbol][name] = "✅" if ok else "❌"

    # === Summary ===
    total_elapsed = time.time() - total_start
    print(f"\n\n{'='*60}")
    print(f"  🧬 NEURONOVA TRAINING COMPLETE — {total_elapsed/60:.1f} min total")
    print(f"{'='*60}")

    for symbol, model_results in results.items():
        print(f"\n  {symbol}:")
        for model_name, status in model_results.items():
            print(f"    {status} {model_name}")

    print(f"\n{'='*60}\n")
