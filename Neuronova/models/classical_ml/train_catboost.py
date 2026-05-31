import os
import logging
import joblib
import optuna
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.isotonic import IsotonicRegression
from sklearn.utils.class_weight import compute_class_weight
import torch

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

CONF_THRESH = 0.55
ENTROPY_THRESH = 0.9

# ================= GPU =================

def enforce_gpu():
    if not torch.cuda.is_available():
        raise EnvironmentError("GPU NOT AVAILABLE")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ================= UTILS =================

def entropy(p):
    return -np.sum(p * np.log(p + 1e-9), axis=1)

def get_purged_cv_splits(X, n_splits=5, embargo=20):
    """Expanding window time-series split with an embargo carefully preventing data leaks."""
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

# ================= TRIPLE BARRIER =================

def triple_barrier(close, horizon=20, vol_window=50):
    ret = close.pct_change()
    vol = ret.rolling(vol_window).std()

    mult = 2.2   # crypto wider barrier
    labels = np.ones(len(close))

    for i in range(len(close) - horizon):
        p0 = close.iloc[i]
        v = vol.iloc[i]

        if np.isnan(v):
            continue

        upper = p0 * (1 + mult * v)
        lower = p0 * (1 - mult * v)
        future = close.iloc[i:i+horizon]

        if future.max() >= upper:
            labels[i] = 2
        elif future.min() <= lower:
            labels[i] = 0

    return labels

# ================= REGIME =================

def add_regime(df):
    df["vol"] = df["close"].pct_change().rolling(50).std()
    df["ema_fast"] = df["close"].ewm(20).mean()
    df["ema_slow"] = df["close"].ewm(100).mean()

    # 3 regimes only: 0=bull-low-vol, 1=bear-low-vol, 2=high-vol
    # default=2 (not 3!) to prevent a spurious 4th regime causing 4x training time
    df["regime"] = np.select(
        [
            (df.ema_fast > df.ema_slow) & (df.vol < df.vol.median()),
            (df.ema_fast < df.ema_slow) & (df.vol < df.vol.median()),
        ],
        [0, 1],
        default=2  # everything high-vol → regime 2
    )

    return df

# ================= DATA =================

def load_data(symbol, interval):
    df = pd.read_parquet(f"data/{symbol}/{interval}/labeled.parquet")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.replace([np.inf,-np.inf],np.nan).dropna()
    if "timestamp" in df.columns:
        df.set_index("timestamp", inplace=True)

    # ✅ Use the curated target from labeled.parquet (reward-based EHP labels)
    # DO NOT override with custom triple_barrier — that diverges from the pipeline
    df = df[df["target"].isin([0, 1, 2])]
    df = add_regime(df)

    y = df["target"].astype(int)

    drop_cols = [
        "target", "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "reward", "pnl", "meta_action", "tp", "sl", "conf_score"
    ]

    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    X = X.select_dtypes(include=[np.number])  # remove bool/object columns
    # Drop all-zero pad_* columns (96 zero-variance columns from SSL encoder padding)
    pad_cols = [c for c in X.columns if c.startswith("pad_")]
    X = X.drop(columns=pad_cols)
    # Sort for time-series splits
    X = X.sort_index()
    y = y.reindex(X.index)
    
    return X, y, df["regime"].reindex(X.index)

# ================= WEIGHTS =================

def compute_weights(y):
    c = np.unique(y)
    w = compute_class_weight("balanced", classes=c, y=y)
    weight_dict = dict(zip(c, w))
    for i in [0, 1, 2]:
        if i not in weight_dict:
            weight_dict[i] = 1.0
    return weight_dict

# ================= OPTUNA =================

def get_objective(Xr, yr, weights, n_splits=3):
    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0),
            "subsample": trial.suggest_float("subsample", 0.5, 0.95),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 100),
            "border_count": trial.suggest_int("border_count", 64, 254),
            "bootstrap_type": "Bernoulli",
            "grow_policy": "Lossguide",
            "max_leaves": trial.suggest_int("max_leaves", 16, 256),
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1",
            "task_type": "GPU",
            "devices": "0",
            "class_weights": weights,
            "early_stopping_rounds": 100,
            "verbose": False
        }

        scores = []
        splits = get_purged_cv_splits(Xr, n_splits=n_splits, embargo=20)
        
        for tr_idx, va_idx in splits:
            m = CatBoostClassifier(**params)
            m.fit(
                Xr.iloc[tr_idx], yr.iloc[tr_idx],
                eval_set=(Xr.iloc[va_idx], yr.iloc[va_idx]),
                use_best_model=True
            )
            p = m.predict(Xr.iloc[va_idx]).astype(int).flatten()
            mask = p != 1
            if mask.sum() < 5: 
                scores.append(0.0)
                continue
            scores.append(f1_score(yr.iloc[va_idx][mask], p[mask], average="macro"))

        return np.mean(scores) if scores else 0.0
    return objective

# ================= TRAIN =================

def train_catboost_final(symbol, interval, n_trials=8, n_splits=3):
    enforce_gpu()
    logging.info(f"\n🚀 Training Limit-Pushing CatBoost Organism for {symbol} {interval}")

    try:
        X, y, regime = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}- {interval}: {e}")
        return

    models = {}        # models[regime][fold]
    calibrators = {}   # calibrators[regime][fold]
    feature_importances = {} # avg importance per regime
    
    meta_rows = []
    meta_targets = []
    
    out_probs_all = []
    out_idx_all = []

    for r in sorted(regime.unique()):
        logging.info(f"\n--- Processing Regime {r} ---")
        idx = regime == r
        Xr, yr = X[idx], y[idx]
        
        if len(Xr) < 100:
            logging.warning(f"Regime {r} has too few samples ({len(Xr)}). Skipping.")
            continue

        weights = compute_weights(yr)

        logging.info(f"Starting Optuna search for Regime {r} ({n_trials} trials)...")
        study = optuna.create_study(direction="maximize")
        study.optimize(get_objective(Xr, yr, weights, n_splits=3), n_trials=n_trials)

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
        logging.info(f"🏆 Best Params for Regime {r}: {p}")

        models[r] = []
        calibrators[r] = []
        regime_importances = []
        
        # Purged CV for full OOF generation & ensembling
        splits = get_purged_cv_splits(Xr, n_splits=n_splits, embargo=20)
        
        oof_probs = np.zeros((len(Xr), 3))
        valid_eval_indices = []

        for fold, (train_idx, eval_idx) in enumerate(splits):
            # Skip folds where train or eval split is missing any of the 3 classes
            train_classes = set(yr.iloc[train_idx].unique())
            eval_classes  = set(yr.iloc[eval_idx].unique())
            required = {0, 1, 2}
            if not required.issubset(train_classes):
                missing = required - train_classes
                logging.warning(f"Regime {r} Fold {fold}: train missing class(es) {missing} — skipping fold to avoid degenerate model.")
                continue
            if not required.issubset(eval_classes):
                missing = required - eval_classes
                logging.warning(f"Regime {r} Fold {fold}: eval missing class(es) {missing} — skipping fold.")
                continue

            valid_eval_indices.extend(eval_idx)
            
            p["random_seed"] = 42 + fold
            model = CatBoostClassifier(**p)

            model.fit(
                Xr.iloc[train_idx], yr.iloc[train_idx],
                eval_set=(Xr.iloc[eval_idx], yr.iloc[eval_idx]),
                use_best_model=True
            )

            probs = model.predict_proba(Xr.iloc[eval_idx])
            oof_probs[eval_idx] = probs
            
            models[r].append(model)
            regime_importances.append(model.get_feature_importance())

            # ================= PROBABILITY CALIBRATION =================
            cal = IsotonicRegression(out_of_bounds="clip")
            correct = (np.argmax(probs, axis=1) == yr.iloc[eval_idx].values).astype(int)
            cal.fit(probs.max(axis=1), correct)
            calibrators[r].append(cal)

            # ================= META FEATURES =================
            conf = probs.max(axis=1)
            ent = entropy(probs)
            spread = probs[:, 2] - probs[:, 0]
            margin = np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]

            # Stack fundamental features + meta inference outputs
            meta_features = np.column_stack([conf, ent, spread, margin])
            # Augment with original features so meta-classifier learns context
            combined_meta = np.hstack([meta_features, Xr.iloc[eval_idx].values])
            
            meta_rows.append(combined_meta)
            meta_targets.append(correct)

            # Final soft output saving (preserve full data depth for Meta-Model)
            out_probs_all.append(probs)
            out_idx_all.append(Xr.iloc[eval_idx].index)
            
        feature_importances[r] = np.mean(regime_importances, axis=0)

    # ================= ADVANCED META CLASSIFIER =================
    if len(meta_rows) > 0:
        logging.info("\n🧠 Training Advanced Meta Classification Organism")
        meta_X = np.vstack(meta_rows)
        meta_y = np.concatenate(meta_targets)
        
        mc_weights = compute_weights(meta_y)
        meta_weight_dict = {0: mc_weights.get(0, 1.0), 1: mc_weights.get(1, 1.0)}

        meta = CatBoostClassifier(
            iterations=800,
            depth=6,
            learning_rate=0.02,
            loss_function="Logloss",
            grow_policy="Lossguide",
            task_type="GPU",
            devices="0",
            early_stopping_rounds=150,
            class_weights=meta_weight_dict,
            verbose=200
        )
        # Train Meta-Classifier with a random split (OOF features are not time series logic locked)
        meta_idx = np.random.permutation(len(meta_X))
        meta_split = int(len(meta_X) * 0.85)
        
        mX_tr, mX_va = meta_X[meta_idx[:meta_split]], meta_X[meta_idx[meta_split:]]
        my_tr, my_va = meta_y[meta_idx[:meta_split]], meta_y[meta_idx[meta_split:]]
        
        if len(np.unique(my_tr)) > 1 and len(np.unique(my_va)) > 1:
            meta.fit(mX_tr, my_tr, eval_set=(mX_va, my_va), use_best_model=True)
        else:
            meta.fit(meta_X, meta_y) 

        os.makedirs(f"models/trained/Assets/{symbol}/{interval}/Classical ML/catboost_ensemble", exist_ok=True)
        joblib.dump({
            "models": models,
            "calibrators": calibrators,
            "meta": meta,
            "feature_columns": X.columns.tolist() 
        }, f"models/trained/Assets/{symbol}/{interval}/Classical ML/catboost_ensemble/catboost_regime.pkl")
        logging.info(f"✅ Saved OOF Ensembles and High-dimensional Meta-Classifier")
    else:
        logging.warning("⚠️ Meta-classifier skipped due to empty OOF rows.")

    # ================= FINAL SOFT OUTPUT (TRIPLE BARRIER READY) =================
    if out_probs_all:
        probs = np.vstack(out_probs_all)
        idx = np.concatenate(out_idx_all)

        df = pd.DataFrame(
            probs,
            columns=["prob_down", "prob_neutral", "prob_up"],
            index=idx
        )

        df.reset_index(inplace=True)
        # Normalize column name to 'timestamp' for meta model compatibility
        if "index" in df.columns and "timestamp" not in df.columns:
            df = df.rename(columns={"index": "timestamp"})
        df["model"] = "catboost"

        out = f"data/processed/{symbol}/{interval}/soft_preds"
        os.makedirs(out, exist_ok=True)
        df.to_parquet(os.path.join(out, "catboost_oof.parquet"), index=False)
        logging.info(f"✅ Saved gated OOF probabilities to {out}/catboost_oof.parquet")

    logging.info("DONE")

# ================= MAIN =================
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=["SOLUSDT"])
    p.add_argument("--interval", default="15m")
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--splits", type=int, default=3)
    a=p.parse_args()

    for s in a.symbols:
        train_catboost_final(s, a.interval, n_trials=a.trials, n_splits=a.splits)

