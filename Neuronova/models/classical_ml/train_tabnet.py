"""
🧬 TabNet — Sequential Attention Organism
========================================
TabNet uses sequential attention to choose which features to reason from at
each decision step, enabling interpretability and better generalization on
tabular data by mimicking decision trees within a neural network.

Pipeline: Optuna HPO → Purged CV (embargo) → Deep OOF Ensemble → Meta-Model
"""

import os
import sys
import time
import logging
import warnings
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import optuna

# Try to import TabNet, install if missing
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
except ImportError:
    logging.info("Installing pytorch-tabnet...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pytorch-tabnet"])
    from pytorch_tabnet.tab_model import TabNetClassifier

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

device = "cuda" if torch.cuda.is_available() else "cpu"
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
#  PURGED CV (with embargo)
# ============================================================

def get_purged_cv_splits(n_samples, n_splits=5, embargo=32):
    if n_samples < 500:
        return [(np.arange(0, int(n_samples * 0.8)), np.arange(int(n_samples * 0.8), n_samples))]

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


# ============================================================
#  MAIN TRAINING PIPELINE
# ============================================================

def train_tabnet_organism(symbol="BTCUSDT", interval="15m", n_trials=20, n_splits=4):
    logging.info(f"\n🚀 Forging TabNet Organism for {symbol} {interval}")

    # Load data
    input_file = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"❌ File not found: {input_file}")

    df = pd.read_parquet(input_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        

    df = df[df["target"].isin([0, 1, 2])].replace([np.inf, -np.inf], np.nan).dropna()
    df = df.sort_values("timestamp").reset_index(drop=True)

    y = df["target"].astype(int).values
    dist = pd.Series(y).value_counts(normalize=True).sort_index()
    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\n{dist.to_string()}")

    timestamps = df["timestamp"].values

    drop_cols = [
        "label", "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "tp", "sl",
        "reward", "timestamp"
    ]
    X_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    X_df = X_df.select_dtypes(include=[np.number])  # remove bool/object columns
    # Drop all-zero pad_* columns (96 zero-variance cols from SSL encoder padding)
    pad_cols = [c for c in X_df.columns if c.startswith("pad_")]
    X_df = X_df.drop(columns=pad_cols)
    feature_cols = X_df.columns.tolist()
    X = X_df.values.astype(np.float32)

    logging.info(f"📊 Input: {len(X)} samples × {X.shape[1]} features (dropped {len(pad_cols)} pad cols)")

    # === OPTUNA SEARCH ===
    # Pre-slice data for HPO to drastically reduce search time while preserving distribution
    HPO_MAX_SAMPLES = 25000
    hpo_start = max(0, len(X) // 4)
    hpo_end = hpo_start + HPO_MAX_SAMPLES
    X_hpo = X[hpo_start:hpo_end]
    y_hpo = y[hpo_start:hpo_end]

    def objective(trial):
        params = {
            "n_d": trial.suggest_int("n_d", 8, 64),
            "n_a": trial.suggest_int("n_a", 8, 64),
            "n_steps": trial.suggest_int("n_steps", 3, 10),
            "gamma": trial.suggest_float("gamma", 1.0, 2.0),
            "n_independent": trial.suggest_int("n_independent", 1, 5),
            "n_shared": trial.suggest_int("n_shared", 1, 5),
            "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-1, log=True),
            "optimizer_params": dict(lr=trial.suggest_float("lr", 1e-3, 1e-1, log=True)),
            "scheduler_params": {"step_size": 10, "gamma": 0.9},
            "scheduler_fn": torch.optim.lr_scheduler.StepLR,
            "mask_type": trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
            "device_name": device,
            "verbose": 0
        }

        # Fast CV for tuning
        splits = get_purged_cv_splits(len(X_hpo), n_splits=2, embargo=32)
        cv_scores = []

        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_hpo[tr_idx], y_hpo[tr_idx]
            X_va, y_va = X_hpo[va_idx], y_hpo[va_idx]

            # Ensure all classes exist in y_tr
            for c in [0, 1, 2]:
                if c not in y_tr:
                    X_tr = np.vstack([X_tr, X_tr[0:1]])
                    y_tr = np.append(y_tr, c)

            # Dynamic balanced weighting — adapts to actual label frequency in each fold
            from sklearn.utils.class_weight import compute_class_weight as _cw
            _classes = np.array([0, 1, 2])
            _cws = _cw('balanced', classes=_classes, y=y_tr)
            w_dict = dict(zip(range(3), _cws))

            clf = TabNetClassifier(**params)
            clf.fit(
                X_train=X_tr, y_train=y_tr,
                eval_set=[(X_va, y_va)],
                eval_name=['valid'],
                eval_metric=['logloss'],
                max_epochs=100, patience=10,
                batch_size=2048, virtual_batch_size=256,
                weights=w_dict
            )
            val_preds = clf.predict_proba(X_va)
            preds_cls = np.argmax(val_preds, axis=1)
            ll = log_loss(y_va, val_preds, labels=[0, 1, 2])
            # Neutral F1 bonus: precision-recall balance on neutral class
            neutral_f1 = f1_score(y_va, preds_cls, labels=[1], average=None, zero_division=0)
            neutral_f1_val = neutral_f1[0] if len(neutral_f1) > 0 else 0.0
            cv_scores.append(ll - 0.2 * neutral_f1_val)

        return np.mean(cv_scores)

    logging.info(f"Starting TabNet HPO ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params.update({"device_name": device, "verbose": 0})
    # Restore nested dicts manually from study
    best_params["optimizer_params"] = dict(lr=best_params.pop("lr"))
    best_params["scheduler_params"] = {"step_size": 10, "gamma": 0.9}
    best_params["scheduler_fn"] = torch.optim.lr_scheduler.StepLR

    logging.info(f"🏆 Best TabNet Params:\n{json.dumps({k:str(v) for k,v in best_params.items()}, indent=4)}")

    # === FINAL ENSEMBLE ===
    splits = get_purged_cv_splits(len(X), n_splits=n_splits, embargo=32)
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/tabnet_ensemble"
    os.makedirs(models_dir, exist_ok=True)

    oof_probs = np.zeros((len(X), 3))
    valid_eval_indices = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        valid_eval_indices.extend(va_idx)
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # Ensure all classes exist in y_tr
        for c in [0, 1, 2]:
            if c not in y_tr:
                X_tr = np.vstack([X_tr, X_tr[0:1]])
                y_tr = np.append(y_tr, c)

        # Dynamic balanced weighting — adapts to actual label frequency in each fold
        from sklearn.utils.class_weight import compute_class_weight as _cw
        _classes = np.array([0, 1, 2])
        _cws = _cw('balanced', classes=_classes, y=y_tr)
        w_dict = dict(zip(range(3), _cws))

        clf = TabNetClassifier(**best_params)
        logging.info(f"Training TabNet Fold {fold+1}/{n_splits}...")

        clf.fit(
            X_train=X_tr, y_train=y_tr,
            eval_set=[(X_va, y_va)],
            eval_name=['valid'],
            eval_metric=['logloss'],
            max_epochs=100, patience=10,
            batch_size=2048, virtual_batch_size=256,
            weights=w_dict
        )

        clf.save_model(f"{models_dir}/tabnet_fold_{fold}")
        
        fold_probs = clf.predict_proba(X_va)
        oof_probs[va_idx] = fold_probs

        acc = accuracy_score(y_va, np.argmax(fold_probs, axis=1))
        print(f"  └─ Fold {fold+1} done | Acc: {acc:.4f}")

    # === SAVE OOF ===
    eval_idx_all = np.sort(np.concatenate([idx for _, idx in splits]))
    final_probs = oof_probs[eval_idx_all]
    final_targets = y[eval_idx_all]
    
    preds_class = np.argmax(final_probs, axis=1)
    logging.info(f"\n--- 💯 TabNet Meta-Ensemble OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(final_targets, preds_class):.4f}")
    logging.info(f"LogLoss: {log_loss(final_targets, final_probs, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(final_targets, preds_class, average='macro'):.4f}")
    logging.info(f"\n{classification_report(final_targets, preds_class)}")

    df_preds = pd.DataFrame(final_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps[eval_idx_all]
    df_preds.sort_values("timestamp", inplace=True)
    df_preds.reset_index(drop=True, inplace=True)
    df_preds["model"] = "tabnet_ensemble"
    
    logging.info(f"Is Chronologically Sorted: {df_preds['timestamp'].is_monotonic_increasing}")

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    df_preds.to_parquet(f"{pred_out_path}/tabnet_ensemble_oof.parquet", index=False)
    logging.info(f"✅ Saved TabNet OOF Predictions to {pred_out_path}/tabnet_ensemble_oof.parquet")

    # Save feature column list for reproducible inference
    import json as _json
    feat_meta_path = f"models/trained/Assets/{symbol}/{interval}/Classical ML/tabnet_ensemble/feature_cols.json"
    with open(feat_meta_path, "w") as f:
        _json.dump(feature_cols, f)
    logging.info(f"✅ Saved feature column list → {feat_meta_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_tabnet_organism(sym, args.interval, args.trials, args.splits)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}", exc_info=True)
