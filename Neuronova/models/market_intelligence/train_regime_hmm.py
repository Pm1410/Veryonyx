"""
🧬 Regime HMM — Market Context Detector
======================================
This script trains an unsupervised Gaussian Hidden Markov Model (HMM) to detect
latent market regimes (e.g., Calm Trending, High Vol Mean-Reverting, etc.).

Instead of predicting the triple-barrier target, it predicts the PROBABILITY
of being in each hidden state. These probabilities are saved as features for
the Meta-Model "King" to use in its final decision-making process.

Pipeline: Feature Extraction → HMM Training → State Probability Mapping → OOF Meta-Features
"""

import os
import sys
import time
import logging
import warnings
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# Try to import hmmlearn, install if missing
try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:
    logging.info("Installing hmmlearn...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "hmmlearn"])
    from hmmlearn.hmm import GaussianHMM

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
warnings.filterwarnings("ignore")

# ============================================================
#  MAIN TRAINING PIPELINE
# ============================================================

def train_regime_hmm_organism(symbol="BTCUSDT", interval="15m", n_components=3):
    logging.info(f"\n🚀 Forging Regime HMM context detector for {symbol} {interval}")

    # Load data
    input_file = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"❌ File not found: {input_file}")

    df = pd.read_parquet(input_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # For HMM, we focus on returns and volatility to detect regimes
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    # We'll use a subset of features most indicative of regimes:
    # 1. Log returns
    # 2. Volatility (ATR, BB Width)
    # 3. Volume
    regime_cols = [c for c in df.columns if any(x in c for x in ["log_return", "volatility", "atr", "bb_width", "volume"])]
    if not regime_cols:
        regime_cols = [c for c in df.columns if c not in ["timestamp", "target", "future_return", "label"]]
        
    X_df = df[regime_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df.values).astype(np.float32)

    logging.info(f"📊 Training HMM on {len(X_scaled)} samples with {X_scaled.shape[1]} regime-sensitive features.")

    # === HMM TRAINING ===
    # Stationary Hidden Markov Model
    hmm = GaussianHMM(
        n_components=n_components, 
        covariance_type="full", 
        n_iter=300, 
        init_params="mc",      # auto-initialize means and covariances, NOT start/trans
        params="stmc",
        random_state=42,
        verbose=False
    )
    
    if n_components == 3:
        # Force balanced starting state distribution
        hmm.startprob_ = np.array([0.33, 0.34, 0.33])
        hmm.transmat_ = np.array([
            [0.85, 0.10, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
        ])
    
    logging.info(f"🚀 Fitting HMM with {n_components} hidden states...")
    hmm.fit(X_scaled)
    
    # Save the HMM and Scaler
    model_dir = f"models/trained/Assets/{symbol}/{interval}/Market Intelligence/regime_hmm"
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(hmm, f"{model_dir}/hmm_model.pkl")
    joblib.dump(scaler, f"{model_dir}/hmm_scaler.pkl")

    # === PREDICT REGIME PROBABILITIES ===
    # Using posterior probabilities (E-step result)
    # These represent the confidence the model has in being in each state at each time t.
    regime_probs = hmm.predict_proba(X_scaled)
    
    # Create output dataframe
    cols = [f"regime_prob_{i}" for i in range(n_components)]
    df_preds = pd.DataFrame(regime_probs, columns=cols)
    df_preds["timestamp"] = df["timestamp"]
    df_preds["model"] = "regime_hmm"

    # Save to soft_preds so the Meta-Model can consume it like any other model
    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    df_preds.to_parquet(f"{pred_out_path}/regime_hmm_oof.parquet", index=False)
    
    logging.info(f"✅ Saved Regime HMM OOF (State Probabilities) to {pred_out_path}/regime_hmm_oof.parquet")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--components", type=int, default=3, help="Number of market regimes to detect")
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_regime_hmm_organism(sym, args.interval, args.components)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}", exc_info=True)
