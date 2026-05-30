import os
import sys
import shutil
import pandas as pd
import numpy as np
import torch
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.features.feature_engineering import build_all_features
from Neuronova.execution.specialist_council import SpecialistCouncil

def fetch_and_save_tf(exchange, symbol, interval, limit, save_root):
    """Fetch recent candles for a specific timeframe and save as raw.parquet."""
    raw = exchange.fetch_ohlcv(symbol, interval, limit=limit + 1)
    df = pd.DataFrame(raw[:-1], columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    
    # Convert types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    out_dir = os.path.join(save_root, symbol, interval)
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(os.path.join(out_dir, "raw.parquet"), index=False)
    return df

def build_live_feature_row(exchange, symbol, council: SpecialistCouncil, interval="15m"):
    """
    Statelessly reconstructs features by fetching multi-timeframe data,
    saving to a temporary directory, and running the exact offline pipeline.
    """
    save_root = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp")
    
    # 1. Fetch multi-timeframe candles to ensure MTF features work
    # 15m (200 candles), 1h (50 candles), 4h (15 candles), 1d (5 candles)
    df_15m = fetch_and_save_tf(exchange, symbol, "15m", 200, save_root)
    fetch_and_save_tf(exchange, symbol, "1h", 50, save_root)
    fetch_and_save_tf(exchange, symbol, "4h", 15, save_root)
    fetch_and_save_tf(exchange, symbol, "1d", 5, save_root)
    
    # Fetch BTC for lead-lag if needed
    if symbol != "BTCUSDT":
        fetch_and_save_tf(exchange, "BTCUSDT", "15m", 200, save_root)

    # Copy macro/funding from real data to temp so the pipeline finds them
    real_data = os.path.join(PROJECT_ROOT, "Neuronova", "data")
    if os.path.exists(os.path.join(real_data, "macro")):
        shutil.copytree(os.path.join(real_data, "macro"), os.path.join(save_root, "macro"), dirs_exist_ok=True)
    
    funding_src = os.path.join(real_data, symbol, "funding")
    if os.path.exists(funding_src):
        shutil.copytree(funding_src, os.path.join(save_root, symbol, "funding"), dirs_exist_ok=True)

    # 2. Run the exact offline feature engineering pipeline on the temp data
    df_features = build_all_features(df_15m, symbol=symbol, timeframe=interval, save_root=save_root)
    
    # 3. Generate SSL embeddings
    # Drop timestamp for sequence building if needed, but the model expects exactly 232 features
    # Wait, the SSL encoder takes what columns? It usually takes the MTF features.
    FEATURE_COLS = [c for c in df_features.columns if c not in ["timestamp", "symbol", "timeframe"]]
    
    if council.ssl_encoder is not None and len(df_features) >= 64:
        try:
            seq_64 = df_features.iloc[-64:][FEATURE_COLS].astype(float).values
            seq_tensor = torch.FloatTensor(seq_64).unsqueeze(0).to(council.device)
            with torch.no_grad():
                ssl_embedding = council.ssl_encoder(seq_tensor).squeeze(0)[-1].cpu().numpy()
                
            for i, val in enumerate(ssl_embedding):
                df_features[f"ssl_{i}"] = val
        except Exception as e:
            print(f"⚠️ SSL embedding generation failed: {e}. Padding with zeros.")
            for i in range(128):
                df_features[f"ssl_{i}"] = 0.0
    else:
        # Pad with zeros if no SSL encoder or not enough data
        for i in range(128):
            df_features[f"ssl_{i}"] = 0.0

    return df_features

def safe_predict(model_name, model_tuple, df_features, feature_cols, device):
    """
    Executes a specialist model safely.
    Returns: (prediction_array, success_bool)
    """
    neutral = np.array([0.33, 0.34, 0.33])
    
    if model_tuple is None:
        return neutral, False
        
    mtype, model = model_tuple
    try:
        if mtype == "xgb":
            # XGBoost JSON load via core wrapper
            row = df_features.iloc[-1:][feature_cols]
            pred = model.predict_proba(row)[0]
        elif mtype == "joblib":
            row = df_features.iloc[-1:][feature_cols]
            pred = model.predict_proba(row)[0]
        elif mtype == "torch":
            # Sequence models typically need last N rows (e.g., 64)
            # Find required sequence length by trying 64, then fallback
            seq_len = 64
            if "tft" in model_name: seq_len = 96
            
            if len(df_features) < seq_len:
                raise ValueError(f"Not enough data for sequence {seq_len}")
                
            seq = df_features.iloc[-seq_len:][feature_cols].values
            seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
            
            with torch.no_grad():
                out = model(seq_tensor)
                # Ensure it's softmaxed
                if out.sum().item() > 1.1 or out.sum().item() < 0.9:
                    out = out.softmax(-1)
                pred = out.cpu().numpy()[0]
        else:
            raise ValueError(f"Unknown model type {mtype}")
            
        if abs(pred.sum() - 1.0) > 0.05:
            raise ValueError(f"Probabilities don't sum to 1: {pred.sum()}")
            
        return pred, True
        
    except Exception as e:
        print(f"⚠️ Specialist {model_name} failed: {e}. Imputing neutral.")
        traceback.print_exc()
        return neutral, False

def get_all_predictions_safe(council: SpecialistCouncil, df_features):
    """
    Runs all 10 specialists in parallel via ThreadPoolExecutor(max_workers=6),
    imputing neutral [0.33, 0.34, 0.33] for any individual failure.
    Returns (meta_row dict, failed_specialists list), or (None, list) if >3 fail.

    max_workers=6 balances parallelism vs GIL contention on CPU:
    - PyTorch deep models release the GIL during tensor ops → benefit most
    - Classical ML (joblib/xgb) may not release GIL → extra workers still reduce I/O wait
    """
    failed_specialists = []
    FEATURE_COLS = [c for c in df_features.columns
                    if c not in ["timestamp", "symbol", "timeframe"]
                    and not c.startswith("ssl_")]
    latest_row = df_features.iloc[-1].to_dict()
    pred_results = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_name = {
            executor.submit(
                safe_predict, name, mtuple, df_features, FEATURE_COLS, council.device
            ): name
            for name, mtuple in council.models.items()
        }
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                pred, success = future.result()
            except Exception as e:
                print(f"⚠️  Specialist {name} thread crashed: {e}. Imputing neutral.")
                pred = np.array([0.33, 0.34, 0.33])
                success = False
            if not success:
                failed_specialists.append(name)
            pred_results[name] = pred

    # Write all results into the latest_row dict
    for name, pred in pred_results.items():
        latest_row[f"{name}_prob_down"]    = float(pred[0])
        latest_row[f"{name}_prob_neutral"] = float(pred[1])
        latest_row[f"{name}_prob_up"]      = float(pred[2])

    if len(failed_specialists) > 3:
        print(f"🚨 {len(failed_specialists)} specialists failed — skipping candle. Failures: {failed_specialists}")
        return None, failed_specialists

    if failed_specialists:
        print(f"⚠️  Degraded prediction: {failed_specialists} imputed as neutral")

    # Extract ONLY the features Meta-King was trained on (exact column order)
    meta_row = {}
    for col in council.meta_features:
        if col in latest_row:
            meta_row[col] = latest_row[col]
        else:
            # Graceful imputation for missing specialist probability columns
            if "prob_down" in col:    meta_row[col] = 0.33
            elif "prob_neutral" in col: meta_row[col] = 0.34
            elif "prob_up" in col:    meta_row[col] = 0.33
            else:                     meta_row[col] = 0.0

    return meta_row, failed_specialists
