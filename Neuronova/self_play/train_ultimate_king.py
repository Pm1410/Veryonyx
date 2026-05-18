import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, accuracy_score
import joblib

# Ensure paths are correct
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from Neuronova.self_play.pnc_meta_king import load_data

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 👑 %(levelname)s: %(message)s')

def train_ultimate_king(symbol="BTCUSDT", interval="15m", n_splits=5):
    logging.info(f"Loading unified dataset for {symbol} {interval}...")
    try:
        X, y, index, model_names, df_price = load_data(symbol, interval)
    except FileNotFoundError as e:
        logging.error(e)
        return
    
    logging.info(f"Unified dataset shape: X={X.shape}, y={y.shape}")
    logging.info(f"Included sub-models: {model_names}")
    
    # Setup cross-validation for OOF predictions
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # We will store OOF predictions here
    oof_preds = np.zeros((len(X), 3))
    
    # Optimized hyperparams for Ultimate King
    # We want a robust model that can handle the very wide, dense feature space.
    # We'll use XGBoost.
    xgb_params = {
        'objective': 'multi:softprob',
        'num_class': 3,
        'eval_metric': 'mlogloss',
        'max_depth': 4,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_estimators': 150,
        'tree_method': 'hist',
        'random_state': 42,
        'n_jobs': -1
    }
    
    logging.info(f"Training Ultimate Meta King with TimeSeriesSplit ({n_splits} splits)...")
    
    # Sort X and y by index to be safe for TimeSeriesSplit
    X_sorted = X.sort_index()
    y_sorted = y.sort_index()
    
    # Drop any non-numeric columns (like timestamps) before training
    X_numeric = X_sorted.select_dtypes(include=[np.number])
    if X_numeric.shape[1] < X_sorted.shape[1]:
        dropped = set(X_sorted.columns) - set(X_numeric.columns)
        logging.warning(f"Dropped non-numeric columns: {dropped}")
        
    X_arr = X_numeric.values
    y_arr = y_sorted.values
    
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_arr)):
        X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
        X_va, y_va = X_arr[val_idx], y_arr[val_idx]
        
        clf = xgb.XGBClassifier(**xgb_params)
        
        # Fit with early stopping
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_tr, y_tr), (X_va, y_va)],
            verbose=False
        )
        
        # Predict on validation set
        preds = clf.predict_proba(X_va)
        oof_preds[val_idx] = preds
        
        loss = log_loss(y_va, preds)
        acc = accuracy_score(y_va, np.argmax(preds, axis=1))
        
        logging.info(f"Fold {fold+1}/{n_splits} - Val LogLoss: {loss:.4f}, Val Acc: {acc:.4f}")
        fold_scores.append(loss)
        
    logging.info(f"Average CV LogLoss: {np.mean(fold_scores):.4f}")
    
    # Train the final model on all data
    logging.info("Training final Ultimate King model on ALL data...")
    final_model = xgb.XGBClassifier(**xgb_params)
    final_model.fit(X_arr, y_arr, eval_set=[(X_arr, y_arr)], verbose=False)
    
    # Fill the NaN for the first fold (which isn't predicted in OOF) with the final model's predictions
    # This ensures we have predictions for the entire dataset
    first_fold_idx = np.where(oof_preds.sum(axis=1) == 0)[0]
    if len(first_fold_idx) > 0:
        oof_preds[first_fold_idx] = final_model.predict_proba(X_arr[first_fold_idx])
    
    # Prepare OOF dataframe
    df_oof = pd.DataFrame(oof_preds, columns=["prob_down", "prob_neutral", "prob_up"], index=X_sorted.index)
    df_oof.index.name = "timestamp"
    
    # Save OOF predictions
    out_dir = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "king_meta_oof.csv")
    df_oof.to_csv(out_path)
    logging.info(f"✅ Saved Ultimate King OOF predictions to {out_path}")
    
    # Save Model Artifact
    model_dir = f"Neuronova/models/trained/Assets/{symbol}/{interval}/Meta King/meta_king"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "ultimate_king.joblib")
    joblib.dump(final_model, model_path)
    logging.info(f"✅ Saved Ultimate King model artifact to {model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Ultimate Meta King")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    args = parser.parse_args()
    
    train_ultimate_king(args.symbol, args.interval)
