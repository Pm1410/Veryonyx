import os
import joblib
import numpy as np
import pandas as pd
import json
import torch
import warnings
import time
import xgboost as xgb
import optuna
import logging
import sys

from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🐉 %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU not available. This script requires GPU for XGBoost hist tree method.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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
            
    if not splits:
        split_p = int(n_samples * 0.8)
        splits.append((np.arange(0, split_p), np.arange(split_p + embargo, n_samples)))
        
    return splits

def add_regime(df):
    df["vol"] = df["close"].pct_change().rolling(50, min_periods=50).std()
    df["ema_fast"] = df["close"].ewm(span=20, min_periods=20).mean()
    df["ema_slow"] = df["close"].ewm(span=100, min_periods=100).mean()
    df.dropna(subset=["vol", "ema_fast", "ema_slow"], inplace=True)

    df["regime"] = np.select(
        [
            (df.ema_fast > df.ema_slow) & (df.vol < df.vol.median()),
            (df.ema_fast < df.ema_slow) & (df.vol < df.vol.median()),
        ],
        [0, 1],
        default=2
    )
    return df

def load_data(symbol="BTCUSDT", interval="15m"):
    path = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature file not found: {path}")
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
    
    df = df[df["target"].isin([0, 1, 2])].replace([np.inf, -np.inf], np.nan).dropna()
    df.set_index("timestamp", inplace=True)
    
    df = df.sort_index()
    # 18-Month Recency Cutoff
    cutoff_date = df.index.max() - pd.DateOffset(months=18)
    df = df[df.index > cutoff_date]
    logging.info(f"Applied 18-month recency cutoff. Rows remaining: {len(df)}")

    
    df = add_regime(df)
    y = df["target"].astype(int)
    dist = pd.Series(y).value_counts(normalize=True).sort_index()
    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\n{dist.to_string()}")

    regime = df["regime"]

    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "reward"
    ]
    X = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number]).astype(np.float32)
    pad_cols = [c for c in X.columns if c.startswith("pad_")]
    X = X.drop(columns=pad_cols)
    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold(threshold=1e-8)
    X_arr = selector.fit_transform(X.values)
    X = pd.DataFrame(X_arr, columns=X.columns[selector.get_support()], index=X.index)
    
    return X, y, regime

def train_xgb_council_member(symbol="BTCUSDT", interval="15m", n_trials=30, n_splits=3):
    enforce_gpu()
    logging.info(f"\n🚀 Forging Limit-Pushing Regime-wise XGBoost Organism for {symbol}_{interval}")
    
    try:
        X, y, regime = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}-{interval}: {e}")
        return

    models = {}
    feature_importances = {}
    out_probs_all = []
    out_idx_all = []
    out_targets_all = []

    model_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/xgb_ensemble"
    os.makedirs(model_dir, exist_ok=True)

    for r in sorted(regime.unique()):
        logging.info(f"\n--- Processing Regime {r} ---")
        idx = regime == r
        Xr, yr = X[idx], y[idx]
        
        if len(Xr) < 100:
            logging.warning(f"Regime {r} has too few samples ({len(Xr)}). Skipping.")
            continue

        regime_splits = 2 if len(Xr) < 3000 else n_splits

        def objective(trial):
            params = {
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": 3,
                "tree_method": "hist",
                "device": "cuda",
                "early_stopping_rounds": 50,
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 8),
                "min_child_weight": trial.suggest_int("min_child_weight", 10, 200),
                "subsample": trial.suggest_float("subsample", 0.4, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 50.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 10.0),
                "n_estimators": trial.suggest_int("n_estimators", 500, 3000)
            }

            splits = get_purged_cv_splits(len(Xr), n_splits=2, embargo=32)
            scores = []

            for tr_idx, va_idx in splits:
                X_tr, y_tr = Xr.iloc[tr_idx], yr.iloc[tr_idx]
                X_va, y_va = Xr.iloc[va_idx], yr.iloc[va_idx]
                class_weights = {0: 1.0, 1: 2.5, 2: 1.0}
                sw_tr = np.array([class_weights[c] for c in y_tr.values])

                for c in [0, 1, 2]:
                    if c not in y_tr.values:
                        X_tr = pd.concat([X_tr, X_tr.iloc[[0]]], ignore_index=True)
                        y_tr = pd.concat([y_tr, pd.Series([c])], ignore_index=True)
                        sw_tr = np.append(sw_tr, 1.0)

                model = xgb.XGBClassifier(**params)
                model.fit(
                    X_tr, y_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_va, y_va)],
                    verbose=False
                )
                
                preds = model.predict_proba(X_va)
                scores.append(log_loss(y_va, preds, labels=[0, 1, 2]))

            return np.mean(scores) if scores else 0.0

        logging.info(f"Starting Optuna search for Regime {r} ({n_trials} trials)...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)
        
        best_params = study.best_params
        best_params.update({
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": 3,
            "tree_method": "hist",
            "device": "cuda",
            "early_stopping_rounds": 50
        })
        
        logging.info(f"🏆 Best XGBoost params discovered for Regime {r}:\n{json.dumps(best_params, indent=4)}")

        splits = get_purged_cv_splits(len(Xr), n_splits=regime_splits, embargo=32)
        
        models[r] = []
        regime_importances = []
        
        for fold, (tr_idx, va_idx) in enumerate(splits):
            X_tr, y_tr = Xr.iloc[tr_idx], yr.iloc[tr_idx]
            X_va, y_va = Xr.iloc[va_idx], yr.iloc[va_idx]
            class_weights = {0: 1.0, 1: 2.5, 2: 1.0}
            sw_tr = np.array([class_weights[c] for c in y_tr.values])

            for c in [0, 1, 2]:
                if c not in y_tr.values:
                    X_tr = pd.concat([X_tr, X_tr.iloc[[0]]], ignore_index=True)
                    y_tr = pd.concat([y_tr, pd.Series([c])], ignore_index=True)
                    sw_tr = np.append(sw_tr, 1.0)
            
            logging.info(f"Training Regime {r} Deep Fold {fold+1}/{regime_splits}...")
            
            best_params["random_state"] = 42 + fold
            model = xgb.XGBClassifier(**best_params)
            model.fit(
                X_tr, y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_va, y_va)],
                verbose=False
            )
            
            probs = model.predict_proba(X_va)
            
            out_probs_all.append(probs)
            out_idx_all.append(Xr.iloc[va_idx].index)
            out_targets_all.append(y_va.values)
            
            models[r].append(model)
            regime_importances.append(model.feature_importances_)
            
            model.save_model(f"{model_dir}/xgb_regime_{r}_fold_{fold}.json")

        feature_importances[r] = np.mean(regime_importances, axis=0)
        top_features = pd.DataFrame({'feature': Xr.columns, 'importance': feature_importances[r]})
        top_features = top_features.sort_values(by='importance', ascending=False).head(20)
        top_features.to_csv(f"{model_dir}/feature_importance_regime_{r}.csv", index=False)

    if out_probs_all:
        probs = np.vstack(out_probs_all)
        idx = np.concatenate(out_idx_all)
        targets = np.concatenate(out_targets_all)
        
        coverage = len(idx) / len(X)
        logging.info(f"OOF Coverage: {coverage:.1%} of total data")
        if coverage < 0.55:
            logging.warning(f"⚠️ Low OOF coverage! King meta will have reduced training data.")

        logging.info(f"\n--- 💯 XGBoost Meta-Ensemble OOF Results ---")
        preds_class = np.argmax(probs, axis=1)
        logging.info(f"Test Accuracy: {accuracy_score(targets, preds_class):.4f}")
        logging.info(f"LogLoss: {log_loss(targets, probs, labels=[0, 1, 2]):.4f}")
        logging.info(f"F1 Score: {f1_score(targets, preds_class, average='macro'):.4f}")
        logging.info(f"\n{classification_report(targets, preds_class)}")

        df_preds = pd.DataFrame(probs, columns=["prob_down", "prob_neutral", "prob_up"], index=idx)
        df_preds.sort_index(inplace=True)
        df_preds.reset_index(inplace=True)
        if "index" in df_preds.columns and "timestamp" not in df_preds.columns:
            df_preds = df_preds.rename(columns={"index": "timestamp"})
        df_preds["model"] = "xgb_ensemble"
        
        pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
        os.makedirs(pred_out_path, exist_ok=True)
        out_file = f"{pred_out_path}/xgb_ensemble_oof.parquet"
        df_preds.to_parquet(out_file, index=False)
        logging.info(f"✅ Saved OOF Probabilities routing to King Meta-Model: {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs='+', default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_xgb_council_member(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training XGB for {sym}: {e}", exc_info=True)