import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import logging

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 🔬 %(message)s")

def get_purged_cv_splits(n_samples, n_splits=5, embargo=32):
    if n_samples < 500:
        return [(np.arange(0, int(n_samples*0.8)), np.arange(int(n_samples*0.8), n_samples))]
        
    fold_size = n_samples // (n_splits + 1)
    splits = []
    
    for i in range(1, n_splits + 1):
        train_end = i * fold_size
        test_start = train_end + embargo
        test_end = test_start + fold_size
        
        if test_start >= n_samples - 10:
            break
        if test_end > n_samples:
            test_end = n_samples
            
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))
            
    return splits

def run_walkforward_validation():
    symbol = "BTCUSDT"
    interval = "15m"
    label_path = f"Neuronova/data/{symbol}/{interval}/labeled_elite.parquet"
    
    if not os.path.exists(label_path):
        logging.error(f"Cannot run validation. Data missing at {label_path}")
        return
        
    df = pd.read_parquet(label_path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        
    df = df.sort_index()
    # 18-Month Recency Cutoff
    cutoff_date = df.index.max() - pd.DateOffset(months=18)
    df = df[df.index > cutoff_date]
    
    y = df["target"].astype(int)
    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "reward"
    ]
    X = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number]).astype(np.float32)
    
    logging.info(f"Loaded {symbol} data. Rows: {len(X)}")
    
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "verbose": -1,
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "n_jobs": -1
    }
    
    # --- 1. Standard Purged CV ---
    logging.info("Running Standard Purged CV...")
    splits_purged = get_purged_cv_splits(len(X), n_splits=5, embargo=32)
    purged_preds = []
    purged_true = []
    
    for tr_idx, va_idx in splits_purged:
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        purged_preds.extend(preds)
        purged_true.extend(y_va.values)
        
    acc_purged = accuracy_score(purged_true, purged_preds)
    
    # --- 2. Walk-Forward CV (12mo train, 3mo test) ---
    logging.info("Running Walk-Forward CV (12m train / 3m test)...")
    wf_preds = []
    wf_true = []
    
    start_date = X.index.min()
    end_date = X.index.max()
    
    current_train_start = start_date
    while True:
        train_end = current_train_start + pd.DateOffset(months=12)
        test_start = train_end + pd.Timedelta(days=1) # rough embargo equivalent
        test_end = test_start + pd.DateOffset(months=3)
        
        if test_start >= end_date:
            break
            
        train_mask = (X.index >= current_train_start) & (X.index < train_end)
        test_mask = (X.index >= test_start) & (X.index < test_end)
        
        X_tr, y_tr = X[train_mask], y[train_mask]
        X_va, y_va = X[test_mask], y[test_mask]
        
        if len(X_tr) < 100 or len(X_va) < 10:
            current_train_start += pd.DateOffset(months=3)
            continue
            
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        
        wf_preds.extend(preds)
        wf_true.extend(y_va.values)
        
        current_train_start += pd.DateOffset(months=3) # Slide window forward by 3 months
        
    acc_wf = accuracy_score(wf_true, wf_preds) if wf_preds else 0.0
    
    logging.info("="*50)
    logging.info(f"Purged CV Accuracy:   {acc_purged:.2%}")
    logging.info(f"Walk-Forward Accuracy:{acc_wf:.2%}")
    
    gap = acc_purged - acc_wf
    logging.info(f"Accuracy Gap:         {gap:.2%}")
    
    if gap > 0.03:
        logging.warning("❌ WARNING: Gap is > 3%. Purged CV may be inflating accuracy.")
    else:
        logging.info("✅ SUCCESS: Gap is <= 3%. Single-split / Purged CV is honest.")

if __name__ == "__main__":
    run_walkforward_validation()
