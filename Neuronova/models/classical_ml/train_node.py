import os
import logging
import warnings
import json
import numpy as np
import pandas as pd
import torch
import optuna
import sys

from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight

try:
    from pytorch_tabular import TabularModel
    from pytorch_tabular.models import NodeConfig
    from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig
except ImportError:
    logging.info("Installing pytorch_tabular...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pytorch_tabular"])
    from pytorch_tabular import TabularModel
    from pytorch_tabular.models import NodeConfig
    from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
import warnings
warnings.filterwarnings("ignore")
for logger_name in logging.root.manager.loggerDict:
    if "pytorch_tabular" in logger_name or "pytorch_lightning" in logger_name:
        logging.getLogger(logger_name).setLevel(logging.ERROR)
        
logging.getLogger("pytorch_tabular").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Extra suppression for tabular_model and node_model specifically since they initialize early
logging.getLogger("pytorch_tabular.tabular_model").setLevel(logging.ERROR)
logging.getLogger("pytorch_tabular.models.node.node_model").setLevel(logging.ERROR)
logging.getLogger("lightning_fabric.utilities.seed").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning.utilities.seed").setLevel(logging.ERROR)

device_type = "gpu" if torch.cuda.is_available() else "cpu"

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
    df.dropna(inplace=True)
    
    drop_cols = [
        "target_3class", "target_binary", "future_return",
        "tp_price", "sl_price", "tp_hit", "sl_hit",
        "hit_both", "target_hit", "stop_hit",
        "tp_return", "sl_return", "ehp",
        "meta_action", "pnl", "conf_score", "reward"
    ]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")
    
    # Drop all-zero pad_* columns (96 zero-variance cols from SSL encoder padding)
    pad_cols = [c for c in df.columns if c.startswith("pad_")]
    df = df.drop(columns=pad_cols)
    
    import re
    df = df.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Ensure target is numeric and present
    if 'target' not in numeric_cols and 'target' in df.columns:
        df['target'] = df['target'].astype(int)
        numeric_cols.append('target')
        
    df = df[numeric_cols]
    
    from sklearn.feature_selection import VarianceThreshold
    feat_cols = [c for c in df.columns if c not in ["target", "regime"]]
    selector = VarianceThreshold(threshold=1e-8)
    selector.fit(df[feat_cols].values)
    valid_feats = np.array(feat_cols)[selector.get_support()].tolist()
    
    final_cols = valid_feats + ["target", "regime"]
    df_final = df[final_cols].copy()
    df_final['target'] = df_final['target'].astype(int)
    dist = pd.Series(df_final['target']).value_counts(normalize=True).sort_index()
    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\n{dist.to_string()}")

    return df_final, valid_feats

def train_node_max_potential(symbol="BTCUSDT", interval="15m", n_trials=10, n_splits=3):
    logging.info(f"\n🚀 Forging Limit-Pushing Regime-wise NODE Organism for {symbol}_{interval}")
    
    try:
        df, valid_feats = load_data(symbol, interval)
    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}-{interval}: {e}")
        return

    models = {}
    out_probs_all = []
    out_idx_all = []
    out_targets_all = []

    model_dir = f"models/trained/Assets/{symbol}/{interval}/Classical ML/node_ensemble"
    os.makedirs(model_dir, exist_ok=True)

    for r in sorted(df["regime"].unique()):
        logging.info(f"\n--- Processing Regime {r} ---")
        df_r = df[df["regime"] == r].drop(columns=["regime"])
        
        if len(df_r) < 500:
            logging.warning(f"Regime {r} has too few samples ({len(df_r)}). Skipping.")
            continue

        # Optuna HPO
        HPO_MAX_SAMPLES = 15000
        hpo_start = max(0, len(df_r) // 4)
        df_hpo = df_r.iloc[hpo_start:hpo_start+HPO_MAX_SAMPLES]
        embargo_size = max(20, len(df_r) // 500)
        
        def objective(trial):
            params = {
                "num_layers": trial.suggest_int("num_layers", 1, 2),
                "num_trees": trial.suggest_categorical("num_trees", [128, 256]),
                "depth": trial.suggest_int("depth", 3, 5),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [128, 256]),
            }

            splits = get_purged_cv_splits(len(df_hpo), n_splits=1, embargo=embargo_size)
            scores = []

            for tr_idx, va_idx in splits:
                torch.cuda.empty_cache()
                df_tr = df_hpo.iloc[tr_idx]
                df_va = df_hpo.iloc[va_idx]

                # Ensure all classes in train
                for c in [0, 1, 2]:
                    if c not in df_tr["target"].values:
                        row = df_tr.iloc[[0]].copy()
                        row["target"] = c
                        df_tr = pd.concat([df_tr, row], ignore_index=True)

                data_config = DataConfig(target=["target"], continuous_cols=valid_feats, categorical_cols=[], normalize_continuous_features=True)
                trainer_config = TrainerConfig(batch_size=params["batch_size"], max_epochs=20, early_stopping_patience=3, checkpoints=None, accelerator=device_type)
                optimizer_config = OptimizerConfig()
                model_config = NodeConfig(task="classification", num_layers=params["num_layers"], num_trees=params["num_trees"], depth=params["depth"], learning_rate=params["learning_rate"])
                
                model = TabularModel(data_config=data_config, model_config=model_config, optimizer_config=optimizer_config, trainer_config=trainer_config, verbose=False)
                
                # Silence output
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                fit_ok = False
                with open(os.devnull, "w") as devnull:
                    sys.stdout = devnull
                    sys.stderr = devnull
                    try:
                        # Hedge fund calibration: 2.0 neutral weight (not 2.5)
                        import torch.nn as nn
                        cw = np.array([1.0, 2.0, 1.0])
                        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to("cuda" if torch.cuda.is_available() else "cpu"))
                        model.fit(train=df_tr, validation=df_va, loss=loss_fn)
                        preds = model.predict(df_va, ret_logits=False)
                        fit_ok = True
                    except (IndexError, RuntimeError):
                        # pytorch_tabular internal metric crashes on degenerate
                        # output shapes (1D tensor) with certain depth/tree combos.
                        # Mark as pruned so Optuna skips this hyperparameter set.
                        pass
                    finally:
                        sys.stdout = old_stdout
                        sys.stderr = old_stderr

                if not fit_ok:
                    raise optuna.exceptions.TrialPruned()

                prob_cols = [c for c in preds.columns if "probability" in c]
                probs = preds[prob_cols].values
                scores.append(log_loss(df_va["target"], probs, labels=[0, 1, 2]))

            return np.mean(scores) if scores else float("inf")

        logging.info(f"Starting Optuna search for Regime {r} ({n_trials} trials)...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, catch=(Exception,))
        
        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not completed:
            logging.warning(f"⚠️ All HPO trials pruned/failed for Regime {r}. Using conservative defaults.")
            best_params = {"num_layers": 1, "num_trees": 128, "depth": 3, "learning_rate": 1e-3, "batch_size": 256}
        else:
            best_params = study.best_params
        logging.info(f"🏆 Best NODE params discovered for Regime {r}:\n{json.dumps(best_params, indent=4)}")

        # Train Ensemble on all data for this regime
        splits = get_purged_cv_splits(len(df_r), n_splits=n_splits, embargo=embargo_size)
        
        models[r] = []
        for fold, (tr_idx, va_idx) in enumerate(splits):
            torch.cuda.empty_cache()
            df_tr = df_r.iloc[tr_idx]
            df_va = df_r.iloc[va_idx]

            for c in [0, 1, 2]:
                if c not in df_tr["target"].values:
                    row = df_tr.iloc[[0]].copy()
                    row["target"] = c
                    df_tr = pd.concat([df_tr, row], ignore_index=True)
            
            logging.info(f"Training Regime {r} Deep Fold {fold+1}/{n_splits}...")
            
            data_config = DataConfig(target=["target"], continuous_cols=valid_feats, categorical_cols=[], normalize_continuous_features=True)
            trainer_config = TrainerConfig(batch_size=best_params["batch_size"], max_epochs=50, early_stopping_patience=5, checkpoints="valid_loss", accelerator=device_type)
            optimizer_config = OptimizerConfig()
            model_config = NodeConfig(task="classification", num_layers=best_params["num_layers"], num_trees=best_params["num_trees"], depth=best_params["depth"], learning_rate=best_params["learning_rate"])
            
            model = TabularModel(data_config=data_config, model_config=model_config, optimizer_config=optimizer_config, trainer_config=trainer_config, verbose=False)
            
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            with open(os.devnull, "w") as devnull:
                sys.stdout = devnull
                sys.stderr = devnull
                try:
                    import torch.nn as nn
                    cw = np.array([1.0, 2.5, 1.0])
                    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to("cuda" if torch.cuda.is_available() else "cpu"))
                    model.fit(train=df_tr, validation=df_va, loss=loss_fn)
                    preds = model.predict(df_va, ret_logits=False)
                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
            prob_cols = sorted([c for c in preds.columns if "probability" in c]) # Ensure target_0, target_1, target_2 order
            probs = preds[prob_cols].values
            
            out_probs_all.append(probs)
            out_idx_all.append(df_r.iloc[va_idx].index)
            out_targets_all.append(df_va["target"].values)
            
            models[r].append(model)
            model.save_model(f"{model_dir}/node_regime_{r}_fold_{fold}")

    if out_probs_all:
        probs = np.vstack(out_probs_all)
        idx = np.concatenate(out_idx_all)
        targets = np.concatenate(out_targets_all)
        
        coverage = len(idx) / len(df)
        logging.info(f"OOF Coverage: {coverage:.1%} of total data")
        if coverage < 0.55:
            logging.warning(f"⚠️ Low OOF coverage! King meta will have reduced training data.")

        logging.info(f"\n--- 💯 NODE Meta-Ensemble OOF Results ---")
        preds_class = np.argmax(probs, axis=1)
        logging.info(f"Test Accuracy: {accuracy_score(targets, preds_class):.4f}")
        logging.info(f"LogLoss: {log_loss(targets, probs, labels=[0, 1, 2]):.4f}")
        logging.info(f"F1 Score: {f1_score(targets, preds_class, average='macro'):.4f}")
        logging.info(f"\n{classification_report(targets, preds_class, zero_division=0)}")

        df_preds = pd.DataFrame(probs, columns=["prob_down", "prob_neutral", "prob_up"], index=idx)
        df_preds.sort_index(inplace=True)
        df_preds.reset_index(inplace=True)
        if "index" in df_preds.columns and "timestamp" not in df_preds.columns:
            df_preds = df_preds.rename(columns={"index": "timestamp"})
        df_preds["model"] = "node_ensemble"
        
        pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
        os.makedirs(pred_out_path, exist_ok=True)
        out_file = f"{pred_out_path}/node_ensemble_oof.parquet"
        df_preds.to_parquet(out_file, index=False)
        logging.info(f"✅ Saved OOF Probabilities routing to King Meta-Model: {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs='+', default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_node_max_potential(symbol=sym, interval=args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training NODE for {sym}: {e}", exc_info=True)
