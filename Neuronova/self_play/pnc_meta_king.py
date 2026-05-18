import os
import sys
import glob
import logging
import itertools
import numpy as np
import pandas as pd
import xgboost as xgb
from tqdm import tqdm
from sklearn.metrics import accuracy_score, log_loss

# Ensure paths are correct
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# Import backtest logic
try:
    from Neuronova.backtest.backtest_king import simulate, TAKE_PROFIT, STOP_LOSS, CONFIDENCE_MIN
except ImportError:
    raise ImportError("Could not import backtest_king.py. Ensure Neuronova/backtest/backtest_king.py exists.")

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 👑 %(levelname)s: %(message)s')

def load_data(symbol, interval):
    base_dir = f"data/processed/{symbol}/{interval}/soft_preds"
    files = glob.glob(f"{base_dir}/*.csv") + glob.glob(f"{base_dir}/*.parquet")
    files = [f for f in files if "king_meta" not in f]
    
    if not files:
        raise FileNotFoundError("❌ No subordinate predictions found.")
        
    dfs = []
    model_names = []
    
    for f in files:
        name = os.path.basename(f).replace(".csv", "").replace(".parquet", "").replace("_oof", "")
        model_names.append(name)
        if f.endswith(".csv"):
            df = pd.read_csv(f)
        else:
            df = pd.read_parquet(f)
        
        # Handle timestamps robustly
        if df.index.name == "timestamp" or "timestamp" in df.columns:
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
            else:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.isna()].sort_index()
            df = df[~df.index.duplicated(keep='first')]
        else:
            # Sniff for other variants
            for cand in ["index", "Unnamed: 0", ""]:
                if cand in df.columns:
                    df = df.rename(columns={cand: "timestamp"})
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                    df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
                    df = df[~df.index.duplicated(keep='first')]
                    break
            else:
                first_col = df.columns[0]
                try:
                    pd.to_datetime(df[first_col].head(5))
                    df = df.rename(columns={first_col: "timestamp"})
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                    df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
                    df = df[~df.index.duplicated(keep='first')]
                except:
                    continue
            
        if "model" in df.columns:
            df = df.drop(columns=["model"])
            
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
        df.columns = [f"{name}_{col}" for col in df.columns]
        dfs.append(df)
        
    X_preds = pd.concat(dfs, axis=1)
    
    label_path = f"data/{symbol}/{interval}/labeled.parquet"
    df_raw = pd.read_parquet(label_path)
    if "timestamp" in df_raw.columns:
        df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"])
        df_raw = df_raw.drop_duplicates(subset="timestamp").set_index("timestamp")
        
    y_raw = df_raw["target"]
    
    # Also save price info for backtesting
    price_cols = ["open", "high", "low", "close", "volume"]
    df_price = df_raw[price_cols] if all(c in df_raw.columns for c in price_cols) else df_raw
    
    drop_cols = ["target", "future_return", "tp_price", "sl_price", "tp_hit", "sl_hit",
                 "hit_both", "target_hit", "stop_hit", "tp_return", "sl_return", "ehp",
                 "reward", "pnl", "meta_action", "tp", "sl", "conf_score"]
                 
    X_features = df_raw.drop(columns=[c for c in drop_cols if c in df_raw.columns], errors="ignore")
    
    df_core = X_features.join(y_raw, how="inner")
    df_final = df_core.join(X_preds, how="left")
    df_final = df_final[df_final["target"].isin([0, 1, 2])].sort_index()
    
    X = df_final.drop(columns=["target"])
    y = df_final["target"].astype(int)
    
    return X, y, df_final.index, model_names, df_price

def evaluate_combination(combo, X_tr, y_tr, X_te, y_te, price_te, core_features):
    # Filter features to only include core features + the specific models in this combo
    combo_cols = core_features.copy()
    for model in combo:
        combo_cols.extend([f"{model}_prob_down", f"{model}_prob_neutral", f"{model}_prob_up"])
        
    # Ensure all required columns exist (some might be missing if model failed)
    combo_cols = [c for c in combo_cols if c in X_tr.columns]
    
    X_tr_sub = X_tr[combo_cols]
    X_te_sub = X_te[combo_cols]
    
    # Train fast XGBoost model (GPU if available)
    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        num_class=3,
        tree_method="hist",
        device="cuda", 
        n_estimators=15,       # EXTREMELY fast train
        max_depth=2,           # Shallow tree
        learning_rate=0.1,
        random_state=42,
        n_jobs=1               # single thread per worker since we use joblib
    )
    
    clf.fit(X_tr_sub, y_tr, verbose=False)
    
    preds_proba = clf.predict_proba(X_te_sub)
    preds_class = np.argmax(preds_proba, axis=1)
    
    acc = accuracy_score(y_te, preds_class)
    try:
        loss = log_loss(y_te, preds_proba, labels=[0, 1, 2])
    except:
        loss = 9.99
        
    pred_df = pd.DataFrame(preds_proba, columns=["prob_down", "prob_neutral", "prob_up"], index=price_te.index)
    
    try:
        stats = simulate(price_te, pred_df, tp=TAKE_PROFIT, sl=STOP_LOSS, conf_min=CONFIDENCE_MIN)
        final_balance = stats["final_balance"]
        return_pct = stats["return_pct"]
        winrate = stats["winrate"]
        trades = stats["num_trades"]
    except Exception as e:
        print(f"Exception in simulate: {e}")
        final_balance = 10000.0
        return_pct = 0.0
        winrate = 0.0
        trades = 0

    return {
        "combination": "+".join(combo),
        "num_models": len(combo),
        "accuracy": round(acc, 4),
        "logloss": round(loss, 4),
        "final_balance": final_balance,
        "return_pct": return_pct,
        "winrate": winrate,
        "trades": trades
    }

from joblib import Parallel, delayed

def main():
    symbol = "BTCUSDT"
    interval = "15m"
    
    logging.info("Loading dataset for Combinatorial Analysis...")
    X, y, timestamps, model_names, df_price = load_data(symbol, interval)
    
    core_features = []
    for col in X.columns:
        if not any(col.startswith(m + "_") for m in model_names):
            core_features.append(col)
            
    split_idx = int(len(X) * 0.8)
    embargo = 40
    
    X_tr, y_tr = X.iloc[:split_idx], y.iloc[:split_idx]
    X_te, y_te = X.iloc[split_idx+embargo:], y.iloc[split_idx+embargo:]
    price_te = df_price.iloc[split_idx+embargo:]
    
    logging.info(f"Train size: {len(X_tr)} | Test size: {len(X_te)}")
    logging.info(f"Found {len(model_names)} models: {model_names}")
    
    all_combos = []
    for r in range(1, len(model_names) + 1):
        combos = list(itertools.combinations(model_names, r))
        all_combos.extend(combos)
        
    logging.info(f"Total combinations to evaluate: {len(all_combos)}")
    
    report_path = os.path.join("Neuronova", "reporting", "meta_king_pnc_sweep.csv")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    # Run loop in parallel
    logging.info("Starting Parallel Execution across 4 workers...")
    
    # We will chunk the evaluation so we can save periodically and show progress
    results = []
    
    # Simple wrapper to show progress bar
    results = Parallel(n_jobs=4, backend="loky")(
        delayed(evaluate_combination)(combo, X_tr, y_tr, X_te, y_te, price_te, core_features)
        for combo in tqdm(all_combos, desc="Evaluating PnC Combinations")
    )
        
    # Final save and sort
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by=["return_pct", "accuracy"], ascending=[False, False])
    df_res.to_csv(report_path, index=False)
    
    logging.info(f"✅ Sweep complete! Results saved to {report_path}")
    
    best = df_res.iloc[0]
    logging.info(f"🏆 BEST COMBINATION FOUND:")
    logging.info(f"Models: {best['combination']}")
    logging.info(f"Balance: ${best['final_balance']} | Return: {best['return_pct']}% | Trades: {best['trades']}")
    logging.info(f"Accuracy: {best['accuracy']} | LogLoss: {best['logloss']}")

if __name__ == "__main__":
    main()
