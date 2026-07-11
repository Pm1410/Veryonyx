import os
import joblib
import optuna
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU NOT AVAILABLE")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def get_purged_cv_splits(n_samples, n_splits=5, embargo=150):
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
            
    if not splits:
        split_p = int(n_samples * 0.8)
        splits.append((np.arange(0, split_p), np.arange(split_p + embargo, n_samples)))
        
    return splits

def load_data(symbol, interval):
    df = pd.read_parquet(f"data/{symbol}/{interval}/labeled.parquet")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        

    df = df.replace([np.inf,-np.inf],np.nan).dropna()
    if "timestamp" in df.columns:
        df.set_index("timestamp", inplace=True)

    df = df[df["target"].isin([0, 1, 2])]
    y = df["target"].astype(int)
    dist = pd.Series(y).value_counts(normalize=True).sort_index()
    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\n{dist.to_string()}")


    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "reward", "pnl", "meta_action", "tp", "sl", "conf_score", "regime"
    ]

    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    pad_cols = [c for c in X.columns if c.startswith("pad_")]
    X = X.drop(columns=pad_cols)
    X = X.sort_index()
    y = y.reindex(X.index)
    
    return X, y

def compute_weights(y):
    # Hedge fund calibration target: 2.0 is selective, not blunt.
    # Neutral recall will improve without collapsing Long/Short recall.
    return {0: 1.0, 1: 2.0, 2: 1.0}

def train_catboost_final(symbol, interval, n_trials=15, n_splits=3):
    enforce_gpu()
    logging.info(f"\n🚀 Training Limit-Pushing CatBoost Organism for {symbol} {interval}")

    try:
        X, y = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}- {interval}: {e}")
        return

    label_dist = y.value_counts(normalize=True)
    logging.info(f"Label distribution:\n{label_dist}")
    for cls in [0, 1, 2]:
        assert label_dist.get(cls, 0) >= 0.005, f"🚨 Class {cls} has <0.5% representation ({label_dist.get(cls,0):.1%}). Labeling is broken. Abort."
    assert label_dist.get(1, 0) < 0.90, "🚨 Neutral class >90%! TP/SL params are wrong. Abort."


    weights = compute_weights(y)

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 50.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10.0),
            "subsample": trial.suggest_float("subsample", 0.4, 0.9),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500),
            "border_count": trial.suggest_int("border_count", 64, 254),
            "bootstrap_type": "Bernoulli",
            "grow_policy": "Lossguide",
            "max_leaves": trial.suggest_int("max_leaves", 16, 128),
            "loss_function": "MultiClass",
            "task_type": "GPU",
            "devices": "0",
            "class_weights": weights,
            "early_stopping_rounds": 50,
            "verbose": False
        }

        scores = []
        splits = get_purged_cv_splits(len(X), n_splits=1, embargo=150)

        for tr_idx, va_idx in splits:
            m = CatBoostClassifier(**params)
            m.fit(
                X.iloc[tr_idx], y.iloc[tr_idx],
                eval_set=(X.iloc[va_idx], y.iloc[va_idx]),
                use_best_model=True
            )
            proba = m.predict_proba(X.iloc[va_idx])
            preds_cls = np.argmax(proba, axis=1)
            ll = log_loss(y.iloc[va_idx], proba, labels=[0, 1, 2])
            # Neutral F1 bonus: same minimise-logloss-minus-neutral_f1 pattern as LGBM
            neutral_f1 = f1_score(y.iloc[va_idx], preds_cls, labels=[1], average=None, zero_division=0)
            neutral_f1_val = neutral_f1[0] if len(neutral_f1) > 0 else 0.0
            scores.append(ll - 0.2 * neutral_f1_val)

        return np.mean(scores) if scores else 10.0

    logging.info(f"Starting Optuna search ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    p = study.best_params
    p["grow_policy"] = "Lossguide"
    p.update({
        "bootstrap_type": "Bernoulli",
        "loss_function": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "class_weights": weights,
        "od_type": "Iter",
        "od_wait": 200,
        "verbose": False
    })
    logging.info(f"🏆 Best Params: {p}")

    models = []
    splits = get_purged_cv_splits(len(X), n_splits=n_splits, embargo=150)
    
    oof_probs = np.zeros((len(X), 3))
    
    model_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/catboost_ensemble"
    os.makedirs(model_dir, exist_ok=True)

    for fold, (train_idx, eval_idx) in enumerate(splits):
        p["random_seed"] = 42 + fold

        # === Hedge fund smart sample weights ===
        y_fold_train = y.iloc[train_idx]
        sw_fold = np.array([weights[c] for c in y_fold_train.values], dtype=float)
        # ATR-tight boost: ambiguous bars near the TP/SL boundary get extra weight
        if "atr_14" in X.columns and "close" in X.columns:
            atr_pct = (X.iloc[train_idx]["atr_14"] / X.iloc[train_idx]["close"].replace(0, np.nan)).fillna(0)
            tight_barrier = atr_pct < atr_pct.median()
            sw_fold[tight_barrier.values] *= 1.3

        model = CatBoostClassifier(**p)

        model.fit(
            X.iloc[train_idx], y.iloc[train_idx],
            sample_weight=sw_fold,
            eval_set=(X.iloc[eval_idx], y.iloc[eval_idx]),
            use_best_model=True
        )

        probs = model.predict_proba(X.iloc[eval_idx])
        oof_probs[eval_idx] = probs
        models.append(model)
        
        model.save_model(f"{model_dir}/catboost_fold_{fold}.cbm")

    logging.info(f"\n--- 💯 Single-Model CatBoost OOF Results ---")
    
    # We only care about evaluation indices where we actually generated predictions
    eval_indices = np.concatenate([va_idx for _, va_idx in splits])
    eval_indices = np.sort(eval_indices)
    
    final_probs = oof_probs[eval_indices]
    final_targets = y.iloc[eval_indices].values
    
    preds_class = np.argmax(final_probs, axis=1)
    logging.info(f"Test Accuracy: {accuracy_score(final_targets, preds_class):.4f}")
    logging.info(f"LogLoss: {log_loss(final_targets, final_probs, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(final_targets, preds_class, average='macro'):.4f}")
    logging.info(f"\n{classification_report(final_targets, preds_class)}")

    df = pd.DataFrame(
        final_probs,
        columns=["prob_down", "prob_neutral", "prob_up"],
        index=X.iloc[eval_indices].index
    )

    df.sort_index(inplace=True)
    df.reset_index(inplace=True)
    if "index" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"index": "timestamp"})
    df["model"] = "catboost"
    
    logging.info(f"Is Chronologically Sorted: {df['timestamp'].is_monotonic_increasing}")

    out = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, "catboost_oof.parquet"), index=False)
    logging.info(f"✅ Saved gated OOF probabilities to {out}/catboost_oof.parquet")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    p.add_argument("--interval", default="15m")
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--splits", type=int, default=3)
    a=p.parse_args()

    for s in a.symbols:
        train_catboost_final(s, a.interval, n_trials=a.trials, n_splits=a.splits)
