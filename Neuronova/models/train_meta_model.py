import os
import glob
import joblib
import logging
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
import optuna

import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, log_loss, f1_score
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight

import sys

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 👑 %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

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
def load_and_merge_data(symbol, interval, pure_ensemble=False):
    base_dir = f"data/processed/{symbol}/{interval}/soft_preds"
    logging.info(f"Scanning {base_dir} for subordinate 'minister' predictions...")
    
    # 1. Dynamically load all model predictions
    all_files = glob.glob(f"{base_dir}/*.csv") + glob.glob(f"{base_dir}/*.parquet")
    all_files = [f for f in all_files if "king" not in f.lower() and "rl_agent" not in f.lower()]
    
    # Deduplicate: prefer parquet over csv if both exist
    file_map = {}
    for f in all_files:
        model_name = os.path.basename(f).split(".")[0].replace("_oof", "")
        if model_name not in file_map or f.endswith(".parquet"):
            file_map[model_name] = f
    
    files = list(file_map.values())
    
    if not files:
        raise FileNotFoundError("❌ No subordinate model predictions found to form the King.")
        
    dfs = []
    model_names = []
    for f in files:
        name = os.path.basename(f).split(".")[0].replace("_oof", "")
        model_names.append(name)
        
        if f.endswith(".csv"):
            df = pd.read_csv(f)
        else:
            df = pd.read_parquet(f)

        # Normalize timestamp
        if df.index.name == "timestamp" or "timestamp" in df.columns:
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
            else:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.isna()].sort_index()
            df = df[~df.index.duplicated(keep='first')]
        else:
            # Try to find timestamp in columns
            rename_candidates = ["index", "Unnamed: 0", ""]
            found = False
            for cand in rename_candidates:
                if cand in df.columns:
                    df = df.rename(columns={cand: "timestamp"})
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                    df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
                    df = df[~df.index.duplicated(keep='first')]
                    found = True
                    break
            if not found:
                # Try the first column if it looks like a date
                first_col = df.columns[0]
                try:
                    pd.to_datetime(df[first_col].head(5))
                    df = df.rename(columns={first_col: "timestamp"})
                    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                    df = df.dropna(subset=["timestamp"]).drop_duplicates(subset="timestamp").set_index("timestamp")
                    df = df[~df.index.duplicated(keep='first')]
                except:
                    logging.warning(f"⚠️ Could not find timestamp for {name}, skipping.")
                    continue
             
        # Drop string model column if present
        if "model" in df.columns:
            df = df.drop(columns=["model"])
            
        # Identify string/categorical columns vs numeric columns
        cat_cols = []
        for col in df.columns:
            if df[col].dtype == object or isinstance(df[col].dtype, pd.CategoricalDtype):
                # Try to convert to numeric first
                try:
                    df[col] = pd.to_numeric(df[col])
                except:
                    cat_cols.append(col)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # One-hot encode categorical columns if any exist
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, dummy_na=False, dtype=float)
            
        # Rename columns to avoid collision
        df.columns = [f"{name}_{col}" for col in df.columns]
        dfs.append(df)
        
    logging.info(f"Found {len(model_names)} Subordinates: {', '.join(model_names)}")
    X_preds = pd.concat(dfs, axis=1) # Outer join across time indices
    
    # Convert all boolean and object columns in X_preds to float numeric
    for col in X_preds.columns:
        if X_preds[col].dtype == object or X_preds[col].dtype == bool:
            X_preds[col] = pd.to_numeric(X_preds[col], errors="coerce")
    
    # 2. Load original market features
    label_path = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(label_path):
         raise FileNotFoundError(f"❌ Cannot find labels/features at {label_path}")
         
    df_raw = pd.read_parquet(label_path)
    if "timestamp" in df_raw.columns:
        df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"])
        df_raw = df_raw.drop_duplicates(subset="timestamp").set_index("timestamp")
        
    if "target" not in df_raw.columns:
        raise ValueError("Missing 'target' column in dataset.")
        
    y_raw = df_raw["target"]
    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        # ── Future-looking barrier metadata (NEVER use as features) ──
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        # ── Other non-feature columns ──
        "reward", "pnl", "meta_action", "tp", "sl", "conf_score",
    ]
    
    # ── EXPLICIT TREND ALIGNMENT FEATURES ──
    if "close_1h" in df_raw.columns and "ema_50_1h" in df_raw.columns:
        df_raw["trend_1h_bullish"] = (df_raw["close_1h"] > df_raw["ema_50_1h"]).astype(int)
    if "close_4h" in df_raw.columns and "ema_50_4h" in df_raw.columns:
        df_raw["trend_4h_bullish"] = (df_raw["close_4h"] > df_raw["ema_50_4h"]).astype(int)
        
    X_features = df_raw.drop(columns=[c for c in drop_cols if c in df_raw.columns], errors="ignore")
    
    if pure_ensemble:
        logging.info("🧹 PURE ENSEMBLE MODE: Stripping all raw features, keeping only subordinate predictions.")
        X_features = pd.DataFrame(index=X_features.index)
        
    # No leakage purge needed – retain all prediction columns from sub-models
    
    # Inner join on core raw data since we *must* have features and targets for training
    df_core = X_features.join(y_raw, how="inner")
    
    # Left join predictions so models that aborted/gated output explicitly generate NaNs
    df_final = df_core.join(X_preds, how="left")
    
    df_final = df_final[df_final["target"].isin([0, 1, 2])]
    df_final = df_final.sort_index()
    
    X = df_final.drop(columns=["target"])
    y = df_final["target"].astype(int)
    
    logging.info(f"Assembled Royal Data Matrix: {X.shape[0]} timestamps, {X.shape[1]} features.")
    
    return X, y, df_final.index
# === Training Logic ===
def train_king_meta(symbol="BTCUSDT", interval="15m", n_trials=10, n_splits=4, pure_ensemble=False):
    # 0. Verify subordinate OOF timestamps are newer than the features parquet
    features_parquet = f"data/{symbol}/{interval}/labeled.parquet"
    if os.path.exists(features_parquet):
        feat_time = os.path.getmtime(features_parquet)
        base_dir = f"data/processed/{symbol}/{interval}/soft_preds"
        sub_files = glob.glob(f"{base_dir}/*.parquet")
        sub_files = [f for f in sub_files if "king" not in f.lower() and "rl_agent" not in f.lower()]
        for f in sub_files:
            if os.path.getmtime(f) < feat_time:
                logging.warning(f"⚠️ Warning: Subordinate OOF file {f} is older than features parquet {features_parquet}!")

    try:
        X, y, timestamps = load_and_merge_data(symbol, interval, pure_ensemble=pure_ensemble)
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return

    if len(X) < 100:
        logging.error("Not enough overlap data to train the King. Aborting.")
        return

    # Chronological 3-way split: 80% Train, 10% Validation, 10% Calibration
    n_samples = len(X)
    train_end = int(n_samples * 0.8)
    val_end = int(n_samples * 0.9)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_calib, y_calib = X.iloc[val_end:], y.iloc[val_end:]

    # Compute global balanced weights for train split
    sample_weights = compute_sample_weight("balanced", y_train)

    # --- HPO subsample for speed (50k rows max, stratified by time) ---
    HPO_ROWS = 50_000
    if len(X_train) > HPO_ROWS:
        hpo_idx = np.linspace(0, len(X_train) - 1, HPO_ROWS, dtype=int)
        X_hpo = X_train.iloc[hpo_idx].reset_index(drop=True)
        y_hpo = y_train.iloc[hpo_idx].reset_index(drop=True)
        sw_hpo = compute_sample_weight("balanced", y_hpo)
    else:
        X_hpo, y_hpo, sw_hpo = X_train, y_train, sample_weights

    # Optuna Objective
    def objective(trial):
        params = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": 3,
            "tree_method": "hist",
            "device": "cuda",
            "early_stopping_rounds": 30,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 15.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "n_estimators": trial.suggest_int("n_estimators", 150, 400)
        }

        # Fast 2-fold tuning on training subsample
        splits = get_purged_cv_splits(len(X_hpo), n_splits=2, embargo=20)
        scores = []
        
        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_hpo.iloc[tr_idx], y_hpo.iloc[tr_idx]
            X_va, y_va = X_hpo.iloc[va_idx], y_hpo.iloc[va_idx]
            sw_tr = sw_hpo[tr_idx]
            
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

    logging.info(f"Starting the King's Architecture Search ({n_trials} trials)...")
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
    
    logging.info(f"🏆 The King has finalized its mental architecture:\n{best_params}")

    # Full Purged OOF Ensembling on X_train
    splits = get_purged_cv_splits(len(X_train), n_splits=n_splits, embargo=20)
    
    out_dir = f"models/trained/Assets/{symbol}/{interval}/Meta King/meta_king"
    os.makedirs(out_dir, exist_ok=True)
    
    oof_probs = np.zeros((len(X), 3))
    valid_eval_indices = []
    models = []
    
    val_preds_list = []
    calib_preds_list = []
    
    for fold, (tr_idx, va_idx) in enumerate(splits):
        valid_eval_indices.extend(va_idx)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
        sw_tr = sample_weights[tr_idx]
        
        best_params["random_state"] = 42 + fold
        model = xgb.XGBClassifier(**best_params)
        model.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        
        # OOF prediction for training fold
        probs_va = model.predict_proba(X_va)
        oof_probs[va_idx] = probs_va
        models.append(model)
        
        # Save uncalibrated model
        model.save_model(f"{out_dir}/king_fold_{fold}_uncalibrated.json")
        
        # Predict on validation split using this fold model
        probs_val = model.predict_proba(X_val)
        val_preds_list.append(probs_val)
        
        # No calibration wrapper, save the raw XGBoost model directly
        joblib.dump(model, f"{out_dir}/king_fold_{fold}.pkl")
        
        # Predict on calibration split using the raw model
        probs_calib = model.predict_proba(X_calib)
        calib_preds_list.append(probs_calib)

    # Average predictions on validation and calibration
    oof_probs[train_end:val_end] = np.mean(val_preds_list, axis=0)
    oof_probs[val_end:] = np.mean(calib_preds_list, axis=0)

    # === KING ENSEMBLE RESULTS ON VALIDATION SPLIT ===
    val_y = y_val
    val_preds_proba = oof_probs[train_end:val_end]
    val_preds_class = np.argmax(val_preds_proba, axis=1)

    logging.info(f"\n--- 👑 King Meta Validation Split Results ---")
    logging.info(f"Val Accuracy: {accuracy_score(val_y, val_preds_class):.4f}")
    logging.info(f"LogLoss: {log_loss(val_y, val_preds_proba, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(val_y, val_preds_class, average='macro'):.4f}")
    logging.info(f"\n{classification_report(val_y, val_preds_class, zero_division=0)}")

    # === KING ENSEMBLE RESULTS ON CALIBRATION SPLIT ===
    calib_y = y_calib
    calib_preds_proba = oof_probs[val_end:]
    calib_preds_class = np.argmax(calib_preds_proba, axis=1)

    logging.info(f"\n--- 👑 King Meta Calibrated Results on Calibration Split ---")
    logging.info(f"Calib Accuracy: {accuracy_score(calib_y, calib_preds_class):.4f}")
    logging.info(f"LogLoss: {log_loss(calib_y, calib_preds_proba, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(calib_y, calib_preds_class, average='macro'):.4f}")
    logging.info(f"\n{classification_report(calib_y, calib_preds_class, zero_division=0)}")

    # King's Cognitive Priorities (Feature Importances)
    f_imps = [m.feature_importances_ for m in models]
    avg_imp = np.mean(f_imps, axis=0)
    imp_df = pd.DataFrame({"feature": X.columns, "importance": avg_imp})
    top_features = imp_df.sort_values("importance", ascending=False).head(20)
    logging.info(f"\n🧠 What the King values most (Ministers vs Environment):\n{top_features.to_string(index=False)}")

    # Save artifact metadata
    joblib.dump({"features": X.columns.tolist()}, f"{out_dir}/king_metadata.pkl")

    # Combine all evaluated indices (OOF train + validation + calibration)
    all_evaluated_indices = sorted(list(set(valid_eval_indices) | set(range(train_end, len(X)))))

    # Save Output
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps
    df_preds = df_preds.iloc[all_evaluated_indices].reset_index(drop=True)
    df_preds["model"] = "king_meta_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    dest = f"{pred_out_path}/king_meta_oof.parquet"
    df_preds.to_parquet(dest, index=False)
    
    logging.info(f"✅ The King's final decrees saved sequentially to {dest}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--pure-ensemble", action="store_true", help="Drop raw features, use only submodel outputs")
    args = parser.parse_args()

    for sym in args.symbols:
        train_king_meta(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits, pure_ensemble=args.pure_ensemble)
