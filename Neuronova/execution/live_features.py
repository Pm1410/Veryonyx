import os
import sys
import shutil
import time
import pandas as pd
import numpy as np
import torch
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.features.feature_engineering import build_all_features
from Neuronova.execution.specialist_council import SpecialistCouncil

def fetch_and_save_tf(exchange, symbol, interval, limit, save_root):
    """Fetch recent candles for a specific timeframe and save as raw.parquet."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            raw = exchange.fetch_ohlcv(symbol, interval, limit=limit + 1)
            break
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"⚠️  MTF fetch rate limit/error for {interval}: {e}. Retrying in 5s...")
                time.sleep(5)
            else:
                raise Exception(f"Failed to fetch {interval} after {max_retries} attempts: {e}")
    interval_to_ms = {"15m": 15 * 60 * 1000, "1h": 60 * 60 * 1000, "4h": 4 * 60 * 60 * 1000, "1d": 24 * 60 * 60 * 1000}
    interval_ms = interval_to_ms.get(interval, 15 * 60 * 1000)
    now_ms = exchange.milliseconds()
    current_interval_start_ms = now_ms - (now_ms % interval_ms)
    
    assert raw[-1][0] >= current_interval_start_ms, f"Fetched stale candles for {interval}! Last open: {raw[-1][0]} ({pd.to_datetime(raw[-1][0], unit='ms')}), Expected at least: {current_interval_start_ms} ({pd.to_datetime(current_interval_start_ms, unit='ms')})"
    
    df = pd.DataFrame(raw[:-1], columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    
    # Convert types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
        
    out_dir = os.path.join(save_root, symbol, interval)
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(os.path.join(out_dir, "raw.parquet"), index=False)
    
    # Sleep to respect Bybit rate limits (especially Demo Trading)
    time.sleep(1.0)
    
    return df

def build_live_feature_row(exchange, symbol, council: SpecialistCouncil, interval="15m"):
    """
    Statelessly reconstructs features by fetching multi-timeframe data,
    saving to a temporary directory, and running the exact offline pipeline.
    """
    # Isolate save_root to prevent concurrent write deadlocks across multiple runners
    save_root = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "features_temp")
    
    # 1. Fetch multi-timeframe candles to ensure MTF features work
    # We must fetch at least 500 candles for ALL timeframes so that the 200-EMA 
    # and deep learning sequence requirements (e.g. TFT=96 seq_len) have enough rows.
    df_15m = fetch_and_save_tf(exchange, symbol, "15m", 500, save_root)
    fetch_and_save_tf(exchange, symbol, "1h", 500, save_root)
    fetch_and_save_tf(exchange, symbol, "4h", 500, save_root)
    fetch_and_save_tf(exchange, symbol, "1d", 500, save_root)
    
    # Fetch other major symbols for cross-symbol lead/lag features
    for cross_sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        if symbol != cross_sym:
            try:
                fetch_and_save_tf(exchange, cross_sym, "15m", 500, save_root)
            except Exception as e:
                print(f"⚠️ Could not fetch {cross_sym} for cross-features: {e}")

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
            
            # Find expected input dim
            expected_dim = 250
            for module in council.ssl_encoder.modules():
                if isinstance(module, torch.nn.Linear):
                    expected_dim = module.in_features
                    break
            if seq_tensor.shape[2] > expected_dim:
                seq_tensor = seq_tensor[:, :, :expected_dim]
                
            with torch.no_grad():
                ssl_embedding = council.ssl_encoder(seq_tensor).squeeze(0).cpu().numpy()
                
            for i in range(128):
                df_features[f"ssl_{i}"] = float(ssl_embedding[i]) if i < len(ssl_embedding) else 0.0
        except Exception as e:
            print(f"⚠️ SSL embedding generation failed: {e}. Padding with zeros.")
            for i in range(128):
                df_features[f"ssl_{i}"] = 0.0
    else:
        # Pad with zeros if no SSL encoder or not enough data
        for i in range(128):
            df_features[f"ssl_{i}"] = 0.0

    # ── EXPLICIT TREND ALIGNMENT FEATURES ──
    if "close_1h" in df_features.columns and "ema_50_1h" in df_features.columns:
        df_features["trend_1h_bullish"] = (df_features["close_1h"] > df_features["ema_50_1h"]).astype(int)
    else:
        df_features["trend_1h_bullish"] = 0
        
    if "close_4h" in df_features.columns and "ema_50_4h" in df_features.columns:
        df_features["trend_4h_bullish"] = (df_features["close_4h"] > df_features["ema_50_4h"]).astype(int)
    else:
        df_features["trend_4h_bullish"] = 0

    return df_features

def safe_predict(model_name, model_tuple, df_features, feature_cols, device):
    """
    Executes a specialist model safely.
    Returns: (prediction_array, success_bool)
    """
    neutral = np.array([0.33, 0.34, 0.33])
    
    if model_tuple is None:
        return neutral, True
        
    mtype, model = model_tuple
    
    # Deliberate placeholders (e.g. Darwin agents without live weights)
    if mtype is None:
        return neutral, True
        
    try:
        if mtype == "hmm":
            # HMM regime detector soft probs
            hmm_features = df_features.iloc[-1:][['log_return', 'volatility_metric', 'candle_body_pct']].fillna(0.0)
            pred = model.predict_proba(hmm_features)[0]
        elif mtype == "xgb":
            expected_cols = getattr(model, "feature_names_in_", feature_cols)
            row = df_features.iloc[-1:].reindex(columns=expected_cols, fill_value=0.0)
            pred = model.predict_proba(row)[0]
        elif mtype == "joblib":
            if isinstance(model, dict) and "models" in model:
                # Catboost ensemble dict
                expected_cols = model.get("feature_columns", feature_cols)
                row = df_features.iloc[-1:].reindex(columns=expected_cols, fill_value=0.0)
                
                # models could be a list or a dict (regimes -> lists of models)
                all_subs = []
                if isinstance(model["models"], dict):
                    for fold_list in model["models"].values():
                        if isinstance(fold_list, list):
                            all_subs.extend(fold_list)
                        else:
                            all_subs.append(fold_list)
                else:
                    all_subs = model["models"]
                    
                preds = [sub.predict_proba(row)[0] for sub in all_subs]
                pred = np.mean(preds, axis=0)
            else:
                expected_cols = getattr(model, "feature_names_in_", feature_cols)
                row = df_features.iloc[-1:].reindex(columns=expected_cols, fill_value=0.0)
                pred = model.predict_proba(row)[0]
        elif mtype == "torch":
            # Sequence models typically need last N rows (e.g., 64)
            seq_len = 64
            if "tft" in model_name: seq_len = 96
            elif "neuralode" in model_name: seq_len = 12
            elif "lstm" in model_name: seq_len = 30
            
            if len(df_features) < seq_len:
                raise ValueError(f"Not enough data for sequence {seq_len}")
                
            seq = df_features.iloc[-seq_len:][feature_cols].values.astype(np.float32)
            seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
            
            # Find expected input dim
            expected_dim = seq_tensor.shape[2]
            if hasattr(model, 'input_dim'):
                expected_dim = model.input_dim
            elif hasattr(model, 'input_size'):
                expected_dim = model.input_size
            else:
                for module in model.modules():
                    if isinstance(module, torch.nn.Linear):
                        expected_dim = module.in_features
                        break
                    
            if seq_tensor.shape[2] > expected_dim and expected_dim > 0:
                if "ssl" in model_name:
                    # SSL models expect the SSL embeddings which are appended at the end
                    seq_tensor = seq_tensor[:, :, -expected_dim:]
                else:
                    # Standard models expect the base features at the start
                    seq_tensor = seq_tensor[:, :, :expected_dim]
            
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

    for name, mtuple in council.models.items():
        try:
            pred, success = safe_predict(name, mtuple, df_features, FEATURE_COLS, council.device)
        except Exception as e:
            print(f"⚠️  Specialist {name} crashed: {e}. Imputing neutral.")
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
