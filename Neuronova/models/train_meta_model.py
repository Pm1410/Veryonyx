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
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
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
def get_purged_cv_splits(n_samples, n_splits=5, embargo=32):
    # Enforce minimum 150-bar embargo to handle label autocorrelation
    embargo = max(embargo, 150)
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
    
    required_models = [
        "catboost_oof.parquet",
        "lgbm_ensemble_oof.parquet",
        "xgb_ensemble_oof.parquet",
        "node_ensemble_oof.parquet",
        "lstm_ssl_ensemble_oof.parquet",
        "tft_ensemble_oof.parquet",
        "tcn_ssl_ensemble_oof.parquet",
        "transformer_ssl_adv_oof.parquet",
        "augmentedode_transformer_oof.parquet",
        "ngboost_ensemble_oof.parquet",
        "tabnet_ensemble_oof.parquet",
    ]
    
    files = []
    missing = []
    for f in required_models:
        path = os.path.join(base_dir, f)
        if os.path.exists(path):
            files.append(path)
        else:
            missing.append(f)
            
    if missing:
        logging.warning(f"⚠️ Missing {len(missing)} required subordinate models: {', '.join(missing)}")
        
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
             
        if "model" in df.columns:
            df = df.drop(columns=["model"])
            
        cat_cols = []
        for col in df.columns:
            if df[col].dtype == object or isinstance(df[col].dtype, pd.CategoricalDtype):
                try:
                    df[col] = pd.to_numeric(df[col])
                except:
                    cat_cols.append(col)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, dummy_na=False, dtype=float)
            
        df.columns = [f"{name}_{col}" for col in df.columns]
        dfs.append(df)
        
    logging.info(f"Found {len(model_names)} Subordinates: {', '.join(model_names)}")
    X_preds = pd.concat(dfs, axis=1, join="inner")
    
    for col in X_preds.columns:
        if X_preds[col].dtype == object or X_preds[col].dtype == bool:
            X_preds[col] = pd.to_numeric(X_preds[col], errors="coerce")
    
    # 2. Load original market features
    label_path = f"data/{symbol}/{interval}/labeled_elite.parquet"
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
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "reward", "pnl", "meta_action", "tp", "sl", "conf_score",
    ]
    
    # ── Derived trend alignment features ──────────────────────────────────────
    if "close_1h" in df_raw.columns and "ema_50_1h" in df_raw.columns:
        df_raw["trend_1h_bullish"] = (df_raw["close_1h"] > df_raw["ema_50_1h"]).astype(float)
    if "close_4h" in df_raw.columns and "ema_50_4h" in df_raw.columns:
        df_raw["trend_4h_bullish"] = (df_raw["close_4h"] > df_raw["ema_50_4h"]).astype(float)
    if "close_1d" in df_raw.columns and "ema_50_1d" in df_raw.columns:
        df_raw["trend_1d_bullish"] = (df_raw["close_1d"] > df_raw["ema_50_1d"]).astype(float)
    # MTF alignment: all three timeframes agree
    if all(c in df_raw.columns for c in ["trend_1h_bullish", "trend_4h_bullish"]):
        df_raw["trend_aligned_bull"] = (df_raw["trend_1h_bullish"] + df_raw.get("trend_4h_bullish", 0)).clip(0, 1)
        df_raw["trend_aligned_bear"] = (2 - df_raw["trend_1h_bullish"] - df_raw.get("trend_4h_bullish", 0)).clip(0, 1)
    # Volatility regime
    if "atr_14" in df_raw.columns:
        df_raw["atr_pct"] = df_raw["atr_14"] / df_raw["close"].replace(0, np.nan)
        df_raw["high_vol_regime"] = (df_raw["atr_pct"] > df_raw["atr_pct"].rolling(100).quantile(0.7)).astype(float)
        
    X_features = df_raw.drop(columns=[c for c in drop_cols if c in df_raw.columns], errors="ignore")
    
    if pure_ensemble:
        logging.info("🧹 PURE ENSEMBLE MODE: Stripping all raw features, keeping only subordinate predictions.")
        X_features = pd.DataFrame(index=X_features.index)
        
    df_core = X_features.join(y_raw, how="inner")
    df_final = df_core.join(X_preds, how="inner")
    df_final = df_final[df_final["target"].isin([0, 1, 2])]
    df_final = df_final.sort_index()
    
    X = df_final.drop(columns=["target"])
    
    latent_cols = [c for c in X.columns if "latent" in c]
    if latent_cols:
        X = X.drop(columns=latent_cols)
        
    y = df_final["target"].astype(int)

    # ── Add AUTOREGRESSIVE LAG FEATURES ───────────────────────────────────────
    # The label autocorrelation is 0.673 — submodel predictions from PREVIOUS bars
    # carry substantial predictive power for the CURRENT bar's label.
    pred_prob_cols = [c for c in X.columns if any(s in c for s in ['_prob_down', '_prob_up', '_prob_neutral', '_pu', '_pd', '_pn'])]
    
    # Core ensemble predictions only (not all 300 columns)
    core_model_cols = [c for c in X.columns if any(
        m in c for m in ['lgbm_ensemble', 'xgb_ensemble', 'catboost', 'node_ensemble', 
                         'darwin_0', 'tcn_ssl_ensemble', 
                         'lstm_ssl_ensemble', 'transformer_ssl_adv']
    ) and any(s in c for s in ['prob_down', 'prob_up', 'prob_neutral'])]
    
    if len(core_model_cols) > 0:
        # Consensus prediction (mean across models)
        prob_down_cols = [c for c in core_model_cols if 'prob_down' in c]
        prob_up_cols = [c for c in core_model_cols if 'prob_up' in c]
        prob_neut_cols = [c for c in core_model_cols if 'prob_neutral' in c]
        
        if prob_down_cols:
            X["consensus_prob_down"] = X[prob_down_cols].mean(axis=1)
        if prob_up_cols:
            X["consensus_prob_up"] = X[prob_up_cols].mean(axis=1)
        if prob_neut_cols:
            X["consensus_prob_neut"] = X[prob_neut_cols].mean(axis=1)
        
        # Predicted label from consensus
        if all(c in X.columns for c in ["consensus_prob_down", "consensus_prob_neut", "consensus_prob_up"]):
            X["consensus_pred"] = np.argmax(X[["consensus_prob_down", "consensus_prob_neut", "consensus_prob_up"]].fillna(1/3).values, axis=1)
            X["consensus_confidence"] = X[["consensus_prob_down", "consensus_prob_neut", "consensus_prob_up"]].fillna(1/3).max(axis=1)
        
        # Lag features: Removed to prevent temporal leakage (Phase 5)
        # for lag in [1, 2, 4, 8, 16]:
        #     for col in lag_source_cols:
        #         X[f"{col}_lag{lag}"] = X[col].shift(lag)
        
        # Rolling agreement: Removed to prevent temporal leakage (Phase 5)
        # if "consensus_pred" in X.columns:
        #     for window in [4, 8, 16]:
        #         X[f"consensus_agreement_{window}b"] = (
        #             X["consensus_pred"].shift(1).rolling(window).apply(
        #                 lambda x: (x == x[-1]).mean() if len(x) > 0 else 0.5
        #             )
        #         )
        
        # Model disagreement (entropy-like measure)
        if prob_down_cols and prob_up_cols:
            X["model_disagreement"] = X[prob_up_cols].std(axis=1) + X[prob_down_cols].std(axis=1)
        
        logging.info(f"✅ Added autoregressive lag features. Total feature count: {X.shape[1]}")
    
    # Fill NaNs from lag operations with 0 (neutral/unknown prior)
    X = X.fillna(0)

    # ── Confidence Margin Gate ─────────────────────────────────────────────────
    # Hedge fund abstention logic: each bar gets a binary signal indicating
    # whether the submodel ensemble is 'decisive' enough to pass to King.
    # Decisiveness = max_prob > 0.52 AND margin between top-2 classes > 0.08
    # This is cleaner than relying on neutral class recall for abstention.
    prob_up_cols   = [c for c in X.columns if c.endswith('_prob_up')]
    prob_dn_cols   = [c for c in X.columns if c.endswith('_prob_down')]
    prob_neu_cols  = [c for c in X.columns if c.endswith('_prob_neutral')]
    if prob_up_cols and prob_dn_cols and prob_neu_cols:
        # Mean probability across all submodels per direction
        mean_up  = X[prob_up_cols].mean(axis=1)
        mean_dn  = X[prob_dn_cols].mean(axis=1)
        mean_neu = X[prob_neu_cols].mean(axis=1)
        prob_stack = pd.concat([mean_dn, mean_neu, mean_up], axis=1)
        prob_stack.columns = ['p_dn', 'p_neu', 'p_up']
        max_prob = prob_stack.max(axis=1)
        # Margin: difference between top and 2nd-highest probability
        sorted_probs = np.sort(prob_stack.values, axis=1)
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
        X['gate_max_prob']     = max_prob
        X['gate_margin']       = margin
        X['gated_signal']      = ((max_prob > 0.52) & (margin > 0.08)).astype(float)
        logging.info(f"✅ Added confidence margin gate. Decisive bars: {X['gated_signal'].mean():.1%}")

    logging.info(f"Assembled Royal Data Matrix: {X.shape[0]} timestamps, {X.shape[1]} features.")

    return X, y, df_final.index
# === Training Logic ===
def train_king_meta(symbol="BTCUSDT", interval="15m", n_trials=10, n_splits=4, pure_ensemble=False):
    # 0. Verify subordinate OOF timestamps are newer than the features parquet
    features_parquet = f"data/{symbol}/{interval}/labeled_elite.parquet"
    if os.path.exists(features_parquet):
        feat_time = os.path.getmtime(features_parquet)
        base_dir = f"data/processed/{symbol}/{interval}/soft_preds"
        sub_files = glob.glob(f"{base_dir}/*.parquet")
        sub_files = [f for f in sub_files if "king" not in f.lower()]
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

    from sklearn.utils.class_weight import compute_class_weight
    classes = np.array([0, 1, 2])
    cw = compute_class_weight('balanced', classes=classes, y=y_train)
    
    # ── UNIVERSAL CONVICTION PENALTY (Fixing the Altcoin Weighting bug) ─────
    # We apply this universally to force the King to take directional risks 
    # instead of playing it safe with the neutral class on ALL symbols.
    logging.info(f"⚖️ Applied Directional Amplification for {symbol}: Penalizing Neutral")
    cw[1] *= 0.25  # Heavily penalize neutral class
    cw[0] *= 1.25  # Amplify short
    cw[2] *= 1.25  # Amplify long

    class_weights = dict(zip(classes, cw))
    sample_weights = np.array([class_weights[c] for c in y_train])


    # --- HPO subsample for speed (50k rows max, stratified by time) ---
    HPO_ROWS = 50_000
    if len(X_train) > HPO_ROWS:
        hpo_idx = np.linspace(0, len(X_train) - 1, HPO_ROWS, dtype=int)
        X_hpo = X_train.iloc[hpo_idx].reset_index(drop=True)
        y_hpo = y_train.iloc[hpo_idx].reset_index(drop=True)
        # We compute sample weights for the HPO subset directly from class_weights
        sw_hpo = np.array([class_weights[c] for c in y_hpo])
    else:
        X_hpo, y_hpo, sw_hpo = X_train, y_train, sample_weights

    # Optuna Objective using CatBoost (The Ultimate Stacker)
    def objective(trial):
        params = {
            "loss_function": "MultiClass",
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            # CRITICAL: Meta-learners must be SHALLOW to prevent destroying base model edge
            "depth": trial.suggest_int("depth", 3, 6), 
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "subsample": trial.suggest_float("subsample", 0.5, 0.95),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.3, 0.9),
            "bootstrap_type": "Bernoulli",
            "verbose": False,
            "task_type": "CPU"
        }

        # Fast 2-fold tuning on training subsample
        splits = get_purged_cv_splits(len(X_hpo), n_splits=2, embargo=32)
        scores = []

        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_hpo.iloc[tr_idx], y_hpo.iloc[tr_idx]
            X_va, y_va = X_hpo.iloc[va_idx], y_hpo.iloc[va_idx]
            sw_tr = sw_hpo[tr_idx]
            sw_va = sw_hpo[va_idx]

            eval_pool = Pool(X_va, y_va, weight=sw_va)
            model = CatBoostClassifier(**params)
            model.fit(
                X_tr, y_tr,
                sample_weight=sw_tr,
                eval_set=eval_pool,
                early_stopping_rounds=30,
                verbose=False
            )
            proba = model.predict_proba(X_va)
            ll = log_loss(y_va, proba, sample_weight=sw_va, labels=[0, 1, 2])
            
            # Add explicit macro_f1 bonus
            preds = np.argmax(proba, axis=1)
            f1 = f1_score(y_va, preds, average="macro")
            scores.append(ll - 0.3 * f1)

        return np.mean(scores)

    logging.info(f"Starting the King's Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)  # Use n_trials from args
    
    best_params = study.best_params
    best_params.update({
        "loss_function": "MultiClass",
        "bootstrap_type": "Bernoulli",
        "verbose": False,
        "task_type": "CPU"
    })
    
    logging.info(f"🏆 The King has finalized its mental architecture:\n{best_params}")

    # Full Purged OOF Ensembling on X_train
    splits = get_purged_cv_splits(len(X_train), n_splits=n_splits, embargo=32)
    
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
        sw_va = sample_weights[va_idx]
        
        eval_pool = Pool(X_va, y_va, weight=sw_va)
        best_params["random_seed"] = 42 + fold
        model = CatBoostClassifier(**best_params)
        model.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=eval_pool,
            early_stopping_rounds=50,
            verbose=False
        )
        
        # OOF prediction for training fold
        probs_va = model.predict_proba(X_va)
        oof_probs[va_idx] = probs_va
        models.append(model)
        
        # Predict on validation split using this fold model
        probs_val = model.predict_proba(X_val)
        val_preds_list.append(probs_val)
        
        # Predict on calibration split using the raw model
        probs_calib = model.predict_proba(X_calib)
        calib_preds_list.append(probs_calib)
        
        joblib.dump(model, f"{out_dir}/king_fold_{fold}.pkl")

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
    f_imps = [m.get_feature_importance() for m in models]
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
    parser.add_argument("--symbols", nargs="+", default=["BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--pure-ensemble", action="store_true", help="Drop raw features, use only submodel outputs")
    args = parser.parse_args()

    for sym in args.symbols:
        train_king_meta(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits, pure_ensemble=args.pure_ensemble)
