import os
import joblib
import json
import logging
import numpy as np
import pandas as pd
import warnings
import time
from typing import Tuple

import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_class_weight

# === Config ===
import sys

warnings.filterwarnings("ignore")
# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
logging.basicConfig(format='[%(asctime)s] %(levelname)s: %(message)s', level=logging.INFO)

# Optuna logging level
optuna.logging.set_verbosity(optuna.logging.WARNING)

# === Utils ===
# === Purged Expanding-Window CV (with embargo to block triple-barrier leakage) ===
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

def remove_low_variance_features(df: pd.DataFrame, threshold: float = 1e-5) -> pd.DataFrame:
    return df.loc[:, df.var() > threshold]

def check_data_integrity(X: pd.DataFrame, y: pd.Series):
    assert not X.isnull().values.any(), "❌ NaNs in features"
    assert np.isfinite(X.select_dtypes(include=[np.number])).all().all(), "❌ Infs in numeric features"
    assert not y.isnull().any(), "❌ NaNs in target"
    assert y.nunique() > 1, f"❌ Target has only one class: {y.unique()}"
    logging.info(f"✅ Passed data checks. Classes: {y.value_counts().to_dict()}")

def load_data(symbol: str, interval: str) -> Tuple[pd.DataFrame, pd.Series]:
    path = f"data/{symbol}/{interval}/labeled_elite.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ File not found: {path}")
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["target"].isin([0, 1, 2])].replace([np.inf, -np.inf], np.nan).dropna()
    df.set_index("timestamp", inplace=True)

    y = df["target"]
    drop_cols = [
        "label", "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "tp", "sl", "reward"
    ]
    X = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number])  # remove bool/object columns
    X = remove_low_variance_features(X)
    check_data_integrity(X, y)
    
    # Sort by time to prevent data leakage in CV
    X = X.sort_index()
    y = y.reindex(X.index)
    return X, y

def train_lgbm_max_potential(symbol: str, interval: str, n_trials: int = 8, n_splits: int = 3):
    logging.info(f"\n🚀 Training High-Performance LightGBM Organism for {symbol} {interval}")
    try:
        X, y = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}-{interval}: {e}")
        return

    trial_start_times = {}

    def objective(trial):
        trial_start_times[trial.number] = time.time()
        print(f"\n🔬 Trial {trial.number+1}/{n_trials} started | {time.strftime('%H:%M:%S')}")

        params = {
            'boosting_type': 'gbdt',
            'objective': 'multiclass',
            'num_class': 3,
            'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1, log=True),
            # Capped at 2500 — early stopping kills excess trees anyway, no need to init 1500
            'n_estimators': trial.suggest_int('n_estimators', 200, 1500),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127), # Expanded upper bound
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_samples': trial.suggest_int('min_child_samples', 20, 300), 
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 20.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 20.0, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0), 
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0), 
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'min_child_weight': 1e-3, # Added safety parameter
            'device': 'gpu',
            'gpu_use_dp': True, # Double precision on GPU prevents float32 binning crashes
            'verbosity': -1,
            'random_state': 42 + trial.number
        }
        
        oof_log_losses = []
        search_splits = get_purged_cv_splits(len(X), n_splits=3, embargo=20)
        for fold_idx, (train_idx, val_idx) in enumerate(search_splits):
            fold_start = time.time()
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Ensure all classes (0,1,2) exist in y_train to prevent LabelEncoder crash on rare folds
            for c in [0, 1, 2]:
                if c not in y_train.values:
                    X_train = pd.concat([X_train, X_train.iloc[[0]]], ignore_index=True)
                    y_train = pd.concat([y_train, pd.Series([c])], ignore_index=True)

            # Dynamic Class Weights
            classes = np.unique(y_train)
            cw_arr = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
            params['class_weight'] = {c: w for c, w in zip(classes, cw_arr)}

            model = LGBMClassifier(**params)
            
            # Early stopping adaptation
            fit_kwargs = {}
            try:
                from lightgbm import early_stopping, log_evaluation
                fit_kwargs['callbacks'] = [early_stopping(stopping_rounds=50, verbose=False), log_evaluation(0)]
            except ImportError:
                fit_kwargs['early_stopping_rounds'] = 50
                fit_kwargs['verbose'] = False

            model.fit(
                X_train, y_train, 
                eval_set=[(X_val, y_val)], 
                **fit_kwargs
            )

            preds_proba = model.predict_proba(X_val)
            loss = log_loss(y_val, preds_proba, labels=[0, 1, 2])
            fold_acc = accuracy_score(y_val, np.argmax(preds_proba, axis=1))
            oof_log_losses.append(loss)
            fold_time = time.time() - fold_start
            print(f"  ├─ Search Fold {fold_idx+1}/3 | LogLoss: {loss:.4f} | Acc: {fold_acc:.4f} | ⏱️ {fold_time:.1f}s")

        mean_loss = np.mean(oof_log_losses)
        trial_time = time.time() - trial_start_times[trial.number]
        completed = [t for t in study.trials if t.value is not None]
        best_so_far = f"{min(t.value for t in completed):.4f}" if completed else "N/A"
        print(f"  └─ Trial {trial.number+1} done | Mean LogLoss: {mean_loss:.4f} | ⏱️ {trial_time:.1f}s | Best so far: {best_so_far}")
        return mean_loss

    logging.info(f"Starting Optuna search | {n_trials} trials × 3 search folds...")
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials)
    
    # Extract Best Params
    best_params = study.best_params
    best_params.update({
        'boosting_type': 'gbdt',
        'objective': 'multiclass',
        'num_class': 3,
        'device': 'gpu',
        'gpu_use_dp': True,
        'verbosity': -1
    })
    logging.info(f"🏆 Best Params Found:\n{json.dumps(best_params, indent=4)}")

    models = []
    feature_importances = []
    oof_preds = np.zeros((len(X), 3))
    
    val_indices_list = []

    # Final ensemble with purged embargo CV
    final_splits = get_purged_cv_splits(len(X), n_splits=n_splits, embargo=20)
    logging.info(f"\n🏋️ Training final ensemble with best params across {len(final_splits)} purged folds...")
    for fold, (train_idx, val_idx) in enumerate(final_splits):
        fold_start = time.time()
        print(f"\n📂 Final Fold {fold+1}/{n_splits} | {time.strftime('%H:%M:%S')}")

        val_indices_list.append(val_idx)
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Ensure all classes exist in y_train
        for c in [0, 1, 2]:
            if c not in y_train.values:
                X_train = pd.concat([X_train, X_train.iloc[[0]]], ignore_index=True)
                y_train = pd.concat([y_train, pd.Series([c])], ignore_index=True)

        classes = np.unique(y_train)
        cw_arr = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        best_params['class_weight'] = {c: w for c, w in zip(classes, cw_arr)}
        
        # Diverse seeds for ensemble
        best_params['random_state'] = 42 + fold
        
        model = LGBMClassifier(**best_params)
        
        fit_kwargs = {}
        try:
            from lightgbm import early_stopping, log_evaluation
            fit_kwargs['callbacks'] = [early_stopping(stopping_rounds=50, verbose=False), log_evaluation(0)]
        except ImportError:
            fit_kwargs['early_stopping_rounds'] = 50
            fit_kwargs['verbose'] = False

        model.fit(
            X_train, y_train, 
            eval_set=[(X_val, y_val)], 
            **fit_kwargs
        )
            
        models.append(model)
        
        val_preds = model.predict_proba(X_val)
        oof_preds[val_idx] = val_preds
        feature_importances.append(model.feature_importances_)
        
        fold_acc = accuracy_score(y_val, np.argmax(val_preds, axis=1))
        fold_f1 = f1_score(y_val, np.argmax(val_preds, axis=1), average='macro')
        fold_loss = log_loss(y_val, val_preds, labels=[0, 1, 2])
        fold_time = time.time() - fold_start
        print(f"  └─ Fold {fold+1} done | Acc: {fold_acc:.4f} | F1: {fold_f1:.4f} | LogLoss: {fold_loss:.4f} | ⏱️ {fold_time:.1f}s")

    # Evaluate Ensemble OOF
    val_indices = np.concatenate(val_indices_list)
    final_y_val = y.iloc[val_indices]
    final_preds_proba = oof_preds[val_indices]
    final_preds_class = np.argmax(final_preds_proba, axis=1)

    logging.info(f"\n--- 💯 Ensemble OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(final_y_val, final_preds_class):.4f}")
    logging.info(f"LogLoss: {log_loss(final_y_val, final_preds_proba, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(final_y_val, final_preds_class, average='macro'):.4f}")
    logging.info(f"\n{classification_report(final_y_val, final_preds_class)}")

    # Feature Importance (Average across folds)
    avg_importance = np.mean(feature_importances, axis=0)
    top_features = pd.DataFrame({'feature': X.columns, 'importance': avg_importance})
    top_features = top_features.sort_values(by='importance', ascending=False).head(20)
    logging.info(f"\n🧬 Top 20 Features driving the organism:\n{top_features.to_string(index=False)}")

    # Save models
    model_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/lgbm_ensemble"
    os.makedirs(model_dir, exist_ok=True)
    
    for i, m in enumerate(models):
        joblib.dump(m, f"{model_dir}/fold_{i}_model.pkl")
    
    # Save the feature importances as well mapping to features.
    top_features.to_csv(f"{model_dir}/feature_importance.csv", index=False)
        
    logging.info(f"✅ Saved Ensemble Models and Feature Importances to {model_dir}")

    # Save OOF predictions
    df_preds = pd.DataFrame(oof_preds, columns=["prob_down", "prob_neutral", "prob_up"], index=X.index)
    # Filter to only the indices that were predicted out-of-fold
    df_preds_val = df_preds.iloc[val_indices].reset_index()
    df_preds_val["model"] = "lgbm_ensemble"
    
    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    df_preds_val.to_parquet(f"{pred_out_path}/lgbm_ensemble_oof.parquet", index=False)
    logging.info(f"✅ Saved OOF Predictions to {pred_out_path}/lgbm_ensemble_oof.parquet")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs='+', default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=8, help="Optuna trials (fast: 8)")
    parser.add_argument("--splits", type=int, default=3, help="Purged CV folds (fast: 3)")
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_lgbm_max_potential(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}")