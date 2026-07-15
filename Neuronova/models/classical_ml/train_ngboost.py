import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from ngboost import NGBClassifier
from ngboost.distns import k_categorical
from ngboost.scores import LogScore
from xgboost import XGBRegressor
import numpy.linalg as la
import warnings
import optuna
import logging
import torch

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🌌 %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# === Patch LogScore.grad to safely handle singular matrices ===
original_grad = LogScore.grad

def safe_grad(self, Y, natural=False):
    try:
        res = original_grad(self, Y, natural=natural)
    except la.LinAlgError:
        grad = self.d_score(Y)
        metric = self.metric()
        jitter = np.eye(metric.shape[-1]) * 1e-6
        metric += jitter
        res = np.linalg.solve(metric, grad[..., None])[..., 0]
        
    # Clip and remove NaNs to prevent XGBRegressor from crashing (Label contains NaN/infinity)
    res = np.nan_to_num(res, nan=0.0, posinf=1e4, neginf=-1e4)
    return np.clip(res, -1e4, 1e4)

LogScore.grad = safe_grad

# === GPU Enforce ===
def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU not available. Base XGBRegressor heavily relies on hist tree method.")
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

def load_data(symbol="BTCUSDT", interval="15m"):
    path = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature file not found: {path}")
        
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
    # Standard format enforcing the 3 classes without flattening them
    df = df[df["target"].isin([0, 1, 2])].replace([np.inf, -np.inf], np.nan).dropna()
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    
    y = df["target"].astype(int).values
    
    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "reward"
    ]
                 
    X_raw = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")
    X_raw = X_raw.select_dtypes(include=[np.number]).astype(np.float32).values
    
    # NGBoost is extremely sensitive to huge feature dimensions and unscaled matrices.
    selector = VarianceThreshold(threshold=1e-5)
    X_sel = selector.fit_transform(X_raw)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_sel)
    
    return X, y, df.index

# === Training Core ===
def train_ngboost_organism(symbol="BTCUSDT", interval="15m", n_trials=20, n_splits=4):
    enforce_gpu()
    logging.info(f"\n🚀 Forging Limit-Pushing NGBoost Multi-Class Organism for {symbol}_{interval}")

    try:
        X, y, timestamps = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}-{interval}: {e}")
        return

    logging.info(f"Assembled data matrix: {X.shape}")

    # Compute sample weights for class imbalance (class 2 is severely underrepresented)
    from sklearn.utils.class_weight import compute_sample_weight
    global_sample_weights = compute_sample_weight("balanced", y)

    # === OPTUNA ARCHITECTURE TUNING ===
    HPO_MAX_SAMPLES = 25000
    if len(X) > HPO_MAX_SAMPLES:
        X_hpo = X[-HPO_MAX_SAMPLES:]
        y_hpo = y[-HPO_MAX_SAMPLES:]
    else:
        X_hpo = X
        y_hpo = y

    def objective(trial):
        # XGBRegressor hyper-params (The Base learner)
        xgb_lr = trial.suggest_float("xgb_lr", 0.01, 0.2, log=True)
        xgb_depth = trial.suggest_int("xgb_depth", 2, 6)
        xgb_estimators = trial.suggest_int("xgb_estimators", 20, 100)
        xgb_colsample = trial.suggest_float("xgb_colsample", 0.3, 1.0)
        
        # NGBoost Native wrapper hyper-params
        ngb_lr = trial.suggest_float("ngb_lr", 0.005, 0.1, log=True)
        ngb_estimators = trial.suggest_int("ngb_estimators", 100, 300)
        ngb_minibatch = trial.suggest_float("ngb_minibatch", 0.5, 1.0)

        # Fast tuning explicitly isolated with an embargo
        splits = get_purged_cv_splits(len(X_hpo), n_splits=1, embargo=20)
        cv_scores = []
        
        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_hpo[tr_idx], y_hpo[tr_idx]
            X_va, y_va = X_hpo[va_idx], y_hpo[va_idx]
            
            # Ensure all classes exist in y_tr to prevent categorical distribution crash
            for c in [0, 1, 2]:
                if c not in y_tr:
                    X_tr = np.vstack([X_tr, X_tr[0:1]])
                    y_tr = np.append(y_tr, c)
                    
            sw_tr = compute_sample_weight("balanced", y_tr)
            
            base_model = XGBRegressor(
                max_depth=xgb_depth,
                learning_rate=xgb_lr,
                n_estimators=xgb_estimators,
                colsample_bytree=xgb_colsample,
                n_jobs=-1,
                verbosity=0,
                random_state=42,
                objective='reg:squarederror',
                tree_method='hist',
                device='cuda'
            )
            
            model = NGBClassifier(
                Dist=k_categorical(3),
                Score=LogScore,
                Base=base_model,
                natural_gradient=True,
                learning_rate=ngb_lr,
                n_estimators=ngb_estimators,
                minibatch_frac=ngb_minibatch,
                verbose=False,
                random_state=42
            )
            
            model.fit(X_tr, y_tr, X_val=X_va, Y_val=y_va, early_stopping_rounds=8, sample_weight=sw_tr)
            preds = model.predict_proba(X_va)
            preds_cls = np.argmax(preds, axis=1)
            ll = log_loss(y_va, preds, labels=[0, 1, 2])
            neutral_f1 = f1_score(y_va, preds_cls, labels=[1], average=None, zero_division=0)
            neutral_f1_val = neutral_f1[0] if len(neutral_f1) > 0 else 0.0
            cv_scores.append(ll - 0.2 * neutral_f1_val)
            
        return np.mean(cv_scores)

    logging.info(f"Starting Optuna Native/Base Dual-Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    logging.info(f"🏆 Best Natural Gradient / Deep XGB Architecture:\n{best_params}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X), n_splits=n_splits, embargo=20)
    
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/ngboost_ensemble"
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
        
        base_model = XGBRegressor(
            max_depth=best_params["xgb_depth"],
            learning_rate=best_params["xgb_lr"],
            n_estimators=best_params["xgb_estimators"],
            colsample_bytree=best_params["xgb_colsample"],
            n_jobs=-1,
            verbosity=0,
            random_state=42 + fold, # Enforce ensemble variability
            objective='reg:squarederror',
            tree_method='hist',
            device='cuda'
        )
        
        model = NGBClassifier(
            Dist=k_categorical(3),
            Score=LogScore,
            Base=base_model,
            natural_gradient=True,
            learning_rate=best_params["ngb_lr"],
            n_estimators=best_params["ngb_estimators"],
            minibatch_frac=best_params["ngb_minibatch"],
            verbose=False, # Speed 
            random_state=42 + fold
        )

        logging.info(f"Training Deep Natural Gradient Fold {fold+1}/{n_splits}...")
        sw_tr = compute_sample_weight("balanced", y_tr)
        model.fit(X_tr, y_tr, X_val=X_va, Y_val=y_va, early_stopping_rounds=12, sample_weight=sw_tr)
        
        probs = model.predict_proba(X_va)
        oof_probs[va_idx] = probs
        
        save_path = f"{models_dir}/ngboost_fold_{fold}.pkl"
        joblib.dump(model, save_path)
        
    logging.info(f"✅ Multi-Class NGBoost Ensemble Models exported safely to {models_dir}")

    # === ENSEMBLE EVALUATION ===
    eval_idx_all = np.sort(np.unique(valid_eval_indices))
    y_true_eval = y[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 Deep NGBoost OOF Multi-Class Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
    logging.info(f"\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "ngboost_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/ngboost_ensemble_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    
    logging.info(f"✅ Saved True Multi-Class OOF Probabilities logically bridging to the Meta King at {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args()

    for symbol in args.symbols:
        try:
            train_ngboost_organism(symbol, args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training NGBoost for {symbol}-{args.interval}: {e}", exc_info=True)