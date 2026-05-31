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

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🐉 %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# === GPU Check ===
def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU not available. This script requires GPU for XGBoost hist tree method.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# === Utils ===
def get_purged_cv_splits(n_samples, n_splits=5, embargo=20):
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

# === Data Loader ===
def load_data(symbol="BTCUSDT", interval="15m"):
    path = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature file not found: {path}")
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["target"].isin([0, 1, 2])].replace([np.inf, -np.inf], np.nan).dropna()
    df.set_index("timestamp", inplace=True)
    
    # Needs to be sorted natively for Time Series CV Ensembles
    df = df.sort_index()
    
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
    # Drop all-zero pad_* columns (96 zero-variance columns from SSL encoder padding)
    pad_cols = [c for c in X.columns if c.startswith("pad_")]
    X = X.drop(columns=pad_cols)
    # Drop any remaining zero-variance features
    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold(threshold=1e-8)
    X_arr = selector.fit_transform(X.values)
    X = pd.DataFrame(X_arr, columns=X.columns[selector.get_support()], index=X.index)
    
    return X, y

# === Main Pipeline ===
def train_xgb_council_member(symbol="BTCUSDT", interval="15m", n_trials=8, n_splits=3):
    enforce_gpu()
    logging.info(f"\n🚀 Forging Ultimate Limit-Pushing XGBoost Council Member for {symbol}_{interval}")
    
    try:
        X, y = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}-{interval}: {e}")
        return

    # To process class imbalance locally and temporally logically
    global_sample_weights = compute_sample_weight("balanced", y)

    # === OPTUNA HYPERPARAMETER TUNING ===
    def objective(trial):
        params = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": 3,
            "tree_method": "hist",
            "device": "cuda",
            "early_stopping_rounds": 50,
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500)
        }

        # Faster 3-fold evaluation during tuning
        splits = get_purged_cv_splits(len(X), n_splits=3, embargo=20)
        scores = []

        for tr_idx, va_idx in splits:
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
            sw_tr = global_sample_weights[tr_idx]

            # Inject dummy rows for any missing class to prevent degenerate folds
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

        return np.mean(scores)

    logging.info(f"Starting Optuna search for XGBoost Organism ({n_trials} trials)...")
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
    
    logging.info(f"🏆 Best XGBoost params discovered:\n{json.dumps(best_params, indent=4)}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X), n_splits=n_splits, embargo=20)
    
    model_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/xgb_ensemble"
    os.makedirs(model_dir, exist_ok=True)
    
    oof_probs = np.zeros((len(X), 3))
    valid_eval_indices = []
    models = []
    
    for fold, (tr_idx, va_idx) in enumerate(splits):
        valid_eval_indices.extend(va_idx)
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
        sw_tr = global_sample_weights[tr_idx]

        # Inject dummy rows for any missing class to prevent degenerate folds
        for c in [0, 1, 2]:
            if c not in y_tr.values:
                logging.warning(f"XGB Fold {fold}: train missing class {c} — injecting dummy row.")
                X_tr = pd.concat([X_tr, X_tr.iloc[[0]]], ignore_index=True)
                y_tr = pd.concat([y_tr, pd.Series([c])], ignore_index=True)
                sw_tr = np.append(sw_tr, 1.0)
        
        logging.info(f"Training Deep Fold {fold+1}/{n_splits}...")
        
        best_params["random_state"] = 42 + fold  # Force varied seeds for ensemble diversity
        model = xgb.XGBClassifier(**best_params)
        model.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        
        probs = model.predict_proba(X_va)
        oof_probs[va_idx] = probs
        models.append(model)
        
        model.save_model(f"{model_dir}/xgb_fold_{fold}.json")

    logging.info(f"✅ Deep XGBoost Ensemble Models saved to {model_dir}")

    # === ENSEMBLE EVALUATION ===
    eval_idx_all = np.concatenate(valid_eval_indices) if len(splits)==1 else np.concatenate([idx for _, idx in splits])
    y_true_eval = y.iloc[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 Deep XGBoost OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
    logging.info(f"\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # Plot top features across ensemble
    f_imps = [m.feature_importances_ for m in models]
    avg_imp = np.mean(f_imps, axis=0)
    imp_df = pd.DataFrame({"feature": X.columns, "importance": avg_imp})
    top_features = imp_df.sort_values("importance", ascending=False).head(20)
    logging.info(f"\n🧬 What the XGBoost Minister values most:\n{top_features.to_string(index=False)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    
    # Map back temporal alignments
    df_preds["timestamp"] = X.index
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "xgb_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/xgb_ensemble_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    
    logging.info(f"✅ Saved OOF Probabilities dynamically routing to the King Meta-Model: {out_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs='+', default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_xgb_council_member(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training XGB for {sym}: {e}", exc_info=True)