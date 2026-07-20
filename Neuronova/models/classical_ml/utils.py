import os
import torch
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU NOT AVAILABLE")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def get_purged_cv_splits(X, n_splits=5, embargo=32):
    """Expanding window time-series split with an embargo carefully preventing data leaks."""
    embargo = max(embargo, 150)
    n_samples = len(X)
    if n_samples < 100:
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
            
    if not splits:
        split_p = int(n_samples * 0.8)
        splits.append((np.arange(0, split_p), np.arange(split_p + embargo, n_samples)))
        
    return splits

def load_data(symbol, interval, root_dir):
    """
    Loads data and separates X, y, and metadata for profit calculations.
    """
    path = os.path.join(root_dir, symbol, interval, "labeled_elite.parquet")
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
    
    df = df.replace([np.inf,-np.inf],np.nan).dropna()
    if "timestamp" in df.columns:
        df.set_index("timestamp", inplace=True)

    df = df[df["target"].isin([0, 1, 2])]
    y = df["target"].astype(int)

    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "reward", "pnl", "meta_action", "tp", "sl", "conf_score"
    ]

    # Preserve drop_cols in metadata
    metadata_cols = [c for c in drop_cols if c in df.columns]
    # Also preserve regime if available
    regime_cols = [c for c in df.columns if 'regime' in c.lower()]
    metadata_cols.extend(regime_cols)
    metadata = df[metadata_cols].copy()

    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    pad_cols = [c for c in X.columns if c.startswith("pad_")]
    X = X.drop(columns=pad_cols)
    X = X.sort_index()
    y = y.reindex(X.index)
    metadata = metadata.reindex(X.index)
    
    return X, y, metadata

def compute_weights(y):
    c = np.unique(y)
    w = compute_class_weight("balanced", classes=c, y=y)
    weight_dict = dict(zip(c, w))
    for i in [0, 1, 2]:
        if i not in weight_dict:
            weight_dict[i] = 1.0
    return weight_dict

def calculate_profit(y_pred, metadata, fee_rate=0.0012):
    """
    Calculates the Sharpe Ratio of the simulated PnL.
    y_pred: array of predicted classes (0=Down, 1=Neutral, 2=Up)
    metadata: DataFrame containing tp_hit, sl_hit, tp_return, sl_return
    fee_rate: round-trip trading fee + slippage (default 0.12%)
    """
    pnls = []
    for i in range(len(y_pred)):
        pred = y_pred[i]
        if pred == 1: # Neutral
            pnls.append(0.0)
            continue
            
        tp_hit_col = metadata.get('tp_hit')
        sl_hit_col = metadata.get('sl_hit')
        
        if tp_hit_col is not None and sl_hit_col is not None:
            tp_hit = tp_hit_col.iloc[i]
            sl_hit = sl_hit_col.iloc[i]
            tp_ret = metadata.get('tp_return', metadata.get('future_return', pd.Series([0.02]*len(metadata)))).iloc[i]
            sl_ret = metadata.get('sl_return', metadata.get('future_return', pd.Series([-0.01]*len(metadata)))).iloc[i]
            
            # Approximate PnL if explicit returns are missing or NaN
            if pd.isna(tp_ret): tp_ret = 0.02
            if pd.isna(sl_ret): sl_ret = -0.01
                
            if tp_hit and not sl_hit:
                raw_pnl = abs(tp_ret)
            elif sl_hit and not tp_hit:
                raw_pnl = -abs(sl_ret)
            elif tp_hit and sl_hit:
                raw_pnl = -abs(sl_ret)
            else:
                ret = metadata.get('future_return', pd.Series([0.0]*len(metadata))).iloc[i]
                if pred == 2:
                    raw_pnl = ret
                elif pred == 0:
                    raw_pnl = -ret
                else:
                    raw_pnl = 0.0
        else:
            # Fallback if dataset hasn't been updated to keep leaky columns
            actual_target = metadata.get('target_3class', metadata.get('target')).iloc[i]
            is_correct = (pred == actual_target)
            if pred == 2: # Long
                raw_pnl = 0.02 if is_correct else -0.01
            elif pred == 0: # Short
                raw_pnl = 0.02 if is_correct else -0.01
            else:
                raw_pnl = 0.0
                
        # Deduct round-trip transaction costs
        net_pnl = raw_pnl - fee_rate
        pnls.append(net_pnl)

    pnl_array = np.array(pnls)
    if len(pnl_array) == 0 or np.all(pnl_array == 0):
        return 0.0
        
    mean_pnl = np.mean(pnl_array)
    std_pnl = np.std(pnl_array)
    
    if std_pnl == 0:
        return 0.0
        
    # Annualized Sharpe ratio (assuming 15m intervals -> ~35040 intervals/year)
    sharpe = (mean_pnl / std_pnl) * np.sqrt(35040)
    return sharpe
