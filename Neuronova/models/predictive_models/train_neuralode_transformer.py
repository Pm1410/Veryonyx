import os
import joblib
import optuna
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
import warnings
import logging
import json
from datetime import datetime
from copy import deepcopy
from sklearn.metrics import classification_report, accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint_adjoint as odeint

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🌌 %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# === Config ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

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

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# === Augmented ODE Physics Engine ===
class AugmentedODEFunc(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, dim)
        )
    def forward(self, t, x): 
        # Float32 enforced strictly for the Runge-Kutta solver
        return self.net(x)

class AugmentedODEBlock(nn.Module):
    def __init__(self, func, aug_dim, step_size=0.2):
        super().__init__()
        self.func = func
        self.aug_dim = aug_dim
        self.step_size = step_size
        
    def forward(self, x):
        B, D = x.shape
        aug = torch.zeros(B, self.aug_dim, dtype=torch.float32).to(x.device)
        x_aug = torch.cat([x, aug], dim=1)
        t = torch.tensor([0, 1], dtype=torch.float32).to(x.device)
        out_aug = odeint(self.func, x_aug, t, method="rk4", options={"step_size": self.step_size})[-1]
        
        if not torch.isfinite(out_aug).all():
            raise ValueError("ODE Singularity: Non-finite ODE propagation state.")
        return out_aug[:, :D]

# === Hybrid Architecture ===
class AugmentedODETransformer(nn.Module):
    def __init__(self, input_dim, params, n_classes=3, seq_len=12):
        super().__init__()
        d_model = params["d_model"]
        aug_dim = params["aug_dim"]
        nhead = params["nhead"]
        nlayers = params["nlayers"]
        dropout = params["dropout"]
        step_size = params["step_size"]

        self.input_proj = nn.Linear(input_dim, d_model)
        self.ode = AugmentedODEBlock(AugmentedODEFunc(d_model + aug_dim), aug_dim=aug_dim, step_size=step_size)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        
        self.cls_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.4),  # Preserved dynamically for MC Inference Epistemic Bounds
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # We manually escape autocast for ODE integration to avoid FP16 integration singularities
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            x = self.input_proj(x)
            B, T, D = x.shape
            x = x.view(B * T, D)
            x = self.ode(x)
            x = x.view(B, T, -1)
            
        with torch.amp.autocast('cuda'):
            x = self.transformer(x)
            return self.cls_head(x)

# === Core Optimizer logic ===
def run_training(model, train_loader, val_loader, optimizer, scheduler, criterion, epochs, patience):
    best_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            
            try:
                out = model(xb)
                loss = criterion(out.float(), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * xb.size(0)
            except ValueError as e:
                # Catch ODE singularities and fail heavily so Optuna prunes this branch
                logging.warning(f"ODE Explosion caught: {e}")
                return None, float('inf')

        scheduler.step(train_loss / len(train_loader.dataset))

        # Eval Tracking
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out.float(), yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
                
    return best_state, best_loss


def train_neuralode_organism(symbol="BTCUSDT", interval="15m", seq_len=12, n_trials=15, n_splits=4):
    logging.info(f"\n🚀 Forging Limit-Pushing Augmented Neural ODE Deep Ensemble for {symbol}-{interval}")

    data_path = f"data/{symbol}/{interval}/labeled.parquet"
    if not os.path.exists(data_path):
        logging.error(f"❌ Missing data: {data_path}")
        return

    df = pd.read_parquet(data_path)
    df = df[df["target"].isin([0, 1, 2])].dropna().reset_index(drop=True)
    # Only cast numeric columns to float32 — avoids crashing on stray datetime/string columns
    # (e.g. a 'datetime' column present in some symbols' labeled.parquet)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].astype(np.float32)
    
    # Build feature list from ONLY numeric columns — prevents any stray string/datetime column
    # from reaching StandardScaler. The name-based exclusion list handles target/meta columns.
    _exclude = {
        "timestamp", "target", "target_3class", "target_binary", "symbol", "future_return",
        "tp_hit", "sl_hit", "meta_action", "reward", "pnl", "conf_score", "tp_price", "sl_price",
        "hit_both", "target_hit", "stop_hit", "tp_return", "sl_return", "ehp"
    }
    features = [
        c for c in numeric_cols
        if c not in _exclude and not c.startswith("pad_")
    ]
    
    X_raw, y_raw = df[features].values, df["target"].astype(int).values
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    
    timestamps = df["timestamp"].values[seq_len:]
    X_seq = np.stack([X[i:i+seq_len] for i in range(len(X) - seq_len)])
    y_seq = y_raw[seq_len:]
    
    # Class weights computed from actual distribution (class 2 is severely underrepresented)
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_seq)
    cw_vals = compute_class_weight("balanced", classes=classes, y=y_seq)
    class_weights = torch.tensor(
        [cw_vals[i] if i < len(cw_vals) else 1.0 for i in range(3)],
        dtype=torch.float32
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # === OPTUNA ARCHITECTURE TUNING ===
    HPO_MAX_SAMPLES = 15000
    if len(X_seq) > HPO_MAX_SAMPLES:
        X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
        y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
    else:
        X_seq_hpo = X_seq
        y_seq_hpo = y_seq

    def objective(trial):
        params = {
            "d_model": trial.suggest_categorical("d_model", [64, 128]),
            "aug_dim": trial.suggest_categorical("aug_dim", [8, 16, 32]), # Continuous state expansion bounds
            "nhead": trial.suggest_categorical("nhead", [2, 4, 8]), 
            "nlayers": trial.suggest_int("nlayers", 1, 2),
            "dropout": trial.suggest_float("dropout", 0.1, 0.4),
            "step_size": trial.suggest_categorical("step_size", [0.2, 0.5]), # Explicit ODE RK4 Solver Step Sizes
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024]) # Huge batches mitigate solver instancing
        }

        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=20)
        cv_losses = []

        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_seq_hpo[tr_idx], y_seq_hpo[tr_idx]
            X_va, y_va = X_seq_hpo[va_idx], y_seq_hpo[va_idx]

            train_loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=params["batch_size"], shuffle=True)
            val_loader = DataLoader(TimeSeriesDataset(X_va, y_va), batch_size=params["batch_size"]*2)

            model = AugmentedODETransformer(X_seq.shape[2], params, seq_len=seq_len).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1)

            best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, criterion, epochs=8, patience=2)
            
            # Prune exploded ODE architectures
            if val_loss == float('inf'):
                raise optuna.TrialPruned()
                
            cv_losses.append(val_loss)

        return np.mean(cv_losses)

    logging.info(f"Starting Continuous-ODE Hybrid Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    logging.info(f"🏆 Best ODE-Transformer Topology:\n{best_params}")

    # === DEEP OOF ENSEMBLING + MC DROPOUT EVALUATION ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=20)
    
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/neuralode_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    
    # Save architecture params for live inference
    best_params["input_dim"] = X_seq.shape[2]
    best_params["seq_len"] = seq_len
    with open(f"{models_dir}/neuralode_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
    
    oof_probs = np.zeros((len(X_seq), 3))
    valid_eval_indices = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        valid_eval_indices.extend(va_idx)
        X_tr, y_tr = X_seq[tr_idx], y_seq[tr_idx]
        X_va, y_va = X_seq[va_idx], y_seq[va_idx]
        
        train_loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=best_params["batch_size"], shuffle=True)
        val_loader = DataLoader(TimeSeriesDataset(X_va, y_va), batch_size=best_params["batch_size"]*2)

        model = AugmentedODETransformer(X_seq.shape[2], best_params, seq_len=seq_len).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)

        logging.info(f"Training Continuous Sequence Flow Fold {fold+1}/{n_splits}...")
        best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, criterion, epochs=15, patience=3)
        
        if best_state is None:
            logging.error(f"❌ ODE Exploded on Fold {fold+1}, bypassing...")
            continue
            
        model.load_state_dict(best_state)
        torch.save(best_state, f"{models_dir}/ode_fold_{fold}.pt")
        
        # === Monte Carlo (MC) Dropout Inference for Epistemic Extraction ===
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.Dropout): m.train() # Force dropout active during verification!
            
        fold_probs = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(DEVICE)
                mc_evals = [torch.softmax(model(xb), dim=1) for _ in range(5)] # Extracting 5 probabilistic dimensions
                out = torch.stack(mc_evals).mean(0).cpu().numpy()
                fold_probs.append(out)
                
        fold_probs = np.concatenate(fold_probs)
        oof_probs[va_idx] = fold_probs

    logging.info(f"✅ Deep Neural ODE Models exported safely to {models_dir}")

    # Save scaler for reproducible inference (must match training normalization)
    import joblib
    joblib.dump(scaler, f"{models_dir}/scaler.pkl")
    logging.info(f"✅ Saved StandardScaler → {models_dir}/scaler.pkl")

    # === EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true_eval = y_seq[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 Neural ODE OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval):.4f}")
    logging.info(f"\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "augmentedode_transformer_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/augmentedode_transformer_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    
    logging.info(f"✅ Saved Deep OOF Continuous-MC Epistemic Probabilities: {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_neuralode_organism(sym, args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}", exc_info=True)
