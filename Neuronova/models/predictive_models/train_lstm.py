import os
import logging
import traceback
from datetime import datetime
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import warnings
import optuna

import sys

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from models.predictive_models.deep_utils import (
    FocalLoss, AsymmetricFocalLoss, get_purged_cv_splits, create_sequences,
    make_loaders, make_class_weights, load_and_fuse_features,
    tta_predict,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

warnings.filterwarnings("ignore")

# === Dataset & CV ===
class SequenceDataset(Dataset):
    def __init__(self, X, y=None, indices=None):
        self.X = X
        self.y = y
        self.indices = indices if indices is not None else np.arange(len(X))
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx): 
        real_idx = self.indices[idx]
        x_val = torch.as_tensor(self.X[real_idx], dtype=torch.float32)
        if self.y is not None:
            return x_val, torch.as_tensor(self.y[real_idx], dtype=torch.long)
        return x_val

def create_sequences(X, y, timestamps, seq_len):
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len-1])
        ts.append(timestamps[i+seq_len-1])
    return np.array(Xs), np.array(ys), np.array(ts)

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

# === Max Potential Architecture ===
class LSTMAttentionClassifier(nn.Module):
    def __init__(self, input_dim, params):
        super().__init__()
        self.lstm_units = params["units"]
        self.lstm_layers = params["layers"]
        self.dropout_rate = params["dropout"]
        
        # --- NEW REGULARIZATION ---
        self.input_ln = nn.LayerNorm(input_dim)
        self.input_drop = nn.Dropout(self.dropout_rate)
        
        self.lstm = nn.LSTM(
            input_dim, 
            self.lstm_units, 
            num_layers=self.lstm_layers,
            batch_first=True, 
            bidirectional=True,
            dropout=self.dropout_rate if self.lstm_layers > 1 else 0
        )
        
        self.mha_embed_dim = self.lstm_units * 2
        # Multihead attention allows sequence dynamics to contextualize the entire sequence
        self.attention = nn.MultiheadAttention(
            embed_dim=self.mha_embed_dim, 
            num_heads=params["heads"], 
            dropout=self.dropout_rate, 
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(self.mha_embed_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        
        fc_units = params.get("fc_units", 64)
        self.fc1 = nn.Linear(self.mha_embed_dim, fc_units)
        self.relu = nn.ReLU()
        self.out = nn.Linear(fc_units, 3)
        self.ssl_head = nn.Linear(self.mha_embed_dim, input_dim)

    def forward(self, x, return_sequence=False):
        # x: (batch, seq_len, features)
        x = self.input_drop(self.input_ln(x))
        lstm_out, _ = self.lstm(x) # lstm_out: (batch, seq, units*2)
        
        # Self-attention over LSTM outputs
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Residual + Norm
        x_att = self.norm(lstm_out + self.dropout(attn_out))
        
        if return_sequence:
            return self.ssl_head(x_att)
            
        # Global Average Pooling across the temporal dimension
        x_pooled = torch.mean(x_att, dim=1) 
        
        x_fc = self.relu(self.fc1(x_pooled))
        x_fc = self.dropout(x_fc)
        return self.out(x_fc)

# === Core Training Logic ===
def configure_trainer(model, params, X, y, train_idx, val_idx, class_weights_tensor=None):
    train_dataset = SequenceDataset(X, y, train_idx)
    val_dataset = SequenceDataset(X, y, val_idx)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=params["batch_size"], 
        shuffle=True, 
        num_workers=0, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=params["batch_size"], 
        shuffle=False, 
        num_workers=0, 
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    # Cosine Annealing with Warm Restarts to aggressively pop out of sharp local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-6)
    
    # FIX: Do not apply class weights here since WeightedRandomSampler already balances the batches.
    # Applying them twice causes massive over-prediction of the minority neutral class.
    # Asymmetric Focal Loss: neutral (class 1) gets gamma_pos=0 (pure CE),
    # Long/Short get gamma_neg=4 (hard-example focus). neutral_weight=2.0 boosts
    # neutral recall without collapsing directional accuracy.
    criterion = AsymmetricFocalLoss(gamma_pos=0, gamma_neg=4, neutral_weight=2.0)
        
    scaler = torch.amp.GradScaler('cuda') # Mixed precision
    return train_loader, val_loader, optimizer, scheduler, criterion, scaler

def run_training(model, train_loader, val_loader, optimizer, scheduler, criterion, scaler, epochs=30, patience=8):
    best_acc = 0.0
    best_loss = float('inf')
    best_f1 = 0.0
    best_model_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                out = model(xb)
                loss = criterion(out.float(), yb)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * xb.size(0)
            
        scheduler.step()
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast('cuda'):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                val_loss += loss.item() * xb.size(0)
                val_preds.append(torch.argmax(out, dim=1).cpu().numpy())
                val_targets.append(yb.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        acc = accuracy_score(val_targets, val_preds)
        f1 = f1_score(val_targets, val_preds, average="macro")
        
        logging.info(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {f1:.4f} | Wait: {wait}/{patience}")

        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_loss = val_loss
            best_acc = acc
            best_f1 = f1
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logging.info(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    return best_model_state, best_acc, best_f1

def train_lstm_organism(symbol="BTCUSDT", interval="15m", seq_len=96, encoder="ssl", n_trials=10, n_splits=3):
    logging.info(f"\n🚀 Forging Deep LSTM Organism (SSL+Raw fusion) for {symbol} {interval}")

    input_file = f"data/{symbol}/{interval}/labeled_elite.parquet"
    df = pd.read_parquet(input_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # ── SSL normalization + raw feature fusion ─────────────────────────────────
    X_all, y_all, timestamps, _ = load_and_fuse_features(symbol, interval, df)
    X_seq, y_seq, ts_seq = create_sequences(X_all, y_all, timestamps, seq_len)
    X_seq = X_seq.astype(np.float32)
    y_seq = y_seq.astype(np.int64)


    logging.info(f"Generated {len(X_seq)} sequences of length {seq_len} with {X_seq.shape[2]} features.")

    # ── Focal Loss (replaces weighted CrossEntropy) ───────────────────────────
    class_weights_t = make_class_weights(y_seq, device)
    # crit is created fresh per-fold in configure_trainer; store weights for that
    _cw = class_weights_t  # keep reference

    # === OPTUNA HYPERPARAMETER SEARCH ===
    HPO_MAX_SAMPLES = 25000
    if len(X_seq) > HPO_MAX_SAMPLES:
        X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
        y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
    else:
        X_seq_hpo = X_seq
        y_seq_hpo = y_seq

    def objective(trial):
        params = {
            "units": trial.suggest_categorical("units", [64, 128, 256]),
            "layers": trial.suggest_int("layers", 1, 3),
            "heads": trial.suggest_categorical("heads", [2, 4, 8]),
            "fc_units": trial.suggest_categorical("fc_units", [32, 64]),
            "dropout": trial.suggest_float("dropout", 0.3, 0.6),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True)
        }
        
        # Ensure embedding dim is divisible by heads (units * 2 because bidirectional)
        embed_dim = params["units"] * 2
        if embed_dim % params["heads"] != 0:
            return 0.0 # invalid architectural combo

        # Fast hold-out setup for tuning
        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=32 + seq_len)
        cv_scores = []
        
        try:
            for tr_idx, va_idx in splits:
                model = LSTMAttentionClassifier(X_seq.shape[2], params).to(device)
                tl, vl, opt, sched, crit, scaler = configure_trainer(
                    model, params, X_seq_hpo, y_seq_hpo, tr_idx, va_idx, class_weights_tensor=class_weights_t
                )
                
                best_state, _, best_f1 = run_training(model, tl, vl, opt, sched, crit, scaler, epochs=10, patience=3)
                cv_scores.append(best_f1)
                
                del model, tl, vl, opt, sched, crit, scaler, best_state
                torch.cuda.empty_cache()
                import gc; gc.collect()
                
            return np.mean(cv_scores)
        except Exception as e:
            if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                logging.warning(f"OOM with batch_size {params['batch_size']}, pruning trial.")
                torch.cuda.empty_cache()
                import gc; gc.collect()
                raise optuna.TrialPruned()
            raise e

    logging.info(f"Starting Optuna Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    if (best_params["units"] * 2) % best_params["heads"] != 0:
         best_params["heads"] = 4 
    
    logging.info(f"🏆 Best LSTM Architecture Params Found:\n{best_params}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=32 + seq_len)
    
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/lstm_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    
    oof_probs = np.zeros((len(X_seq), 3))
    valid_eval_indices = []

    # Save architecture params for live inference
    best_params["input_dim"] = X_seq.shape[2]
    best_params["seq_len"] = seq_len
    with open(f"{models_dir}/lstm_params.json", "w") as f:
        json.dump(best_params, f, indent=4)

    for fold, (train_idx, eval_idx) in enumerate(splits):
        valid_eval_indices.extend(eval_idx)
        
        model = LSTMAttentionClassifier(X_seq.shape[2], best_params).to(device)
        tl, vl, opt, sched, crit, scaler = configure_trainer(
            model, best_params, X_seq, y_seq, train_idx, eval_idx, class_weights_tensor=class_weights_t
        )
        
        # === PHASE 1: SSL PRETRAINING ===
        logging.info(f"Phase 1: Masked Sequence Pretraining for Fold {fold+1}...")
        
        # Create DataLoader for a subset of the train fold data (unsupervised pretraining to prevent leakage)
        ssl_indices = np.random.choice(train_idx, min(30000, len(train_idx)), replace=False)
        full_dataset = torch.utils.data.TensorDataset(torch.as_tensor(X_seq[ssl_indices], dtype=torch.float32))
        full_loader = torch.utils.data.DataLoader(full_dataset, batch_size=best_params["batch_size"], shuffle=True, pin_memory=True, num_workers=0)
        
        ssl_lr = max(best_params["lr"] * 2, 5e-4) # SSL needs higher LR
        ssl_optimizer = torch.optim.Adam(model.parameters(), lr=ssl_lr)
        model.train()
        
        best_ssl_loss = float('inf')
        ssl_patience_counter = 0
        ssl_patience = 4
        best_ssl_state = None
        
        for epoch in range(15):
            ssl_loss_total = 0.0
            for (xb,) in full_loader:
                xb = xb.to(device, non_blocking=True)
                mask = torch.rand(xb.shape[:2], device=device) < 0.15
                masked_xb = xb.clone()
                masked_xb[mask] = 0.0
                
                ssl_optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    reconstruction = model(masked_xb, return_sequence=True)
                    loss = torch.nn.functional.mse_loss(reconstruction[mask], xb[mask])
                
                scaler.scale(loss).backward()
                scaler.step(ssl_optimizer)
                scaler.update()
                ssl_loss_total += loss.item() * xb.size(0)
                
            epoch_loss = ssl_loss_total / len(full_loader.dataset)
            logging.info(f"  SSL Epoch {epoch+1}/15 - MSE Loss: {epoch_loss:.4f}")
            
            if epoch_loss < best_ssl_loss:
                best_ssl_loss = epoch_loss
                best_ssl_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                ssl_patience_counter = 0
            else:
                ssl_patience_counter += 1
                
            if epoch_loss < 0.05:
                logging.info(f"  SSL converged sufficiently at epoch {epoch+1}")
                if best_ssl_state is not None:
                    model.load_state_dict(best_ssl_state)
                break

            if ssl_patience_counter >= ssl_patience:
                logging.info(f"  SSL Early stopping triggered at epoch {epoch+1}")
                if best_ssl_state is not None:
                    model.load_state_dict(best_ssl_state)
                break
                
        logging.info(f"  Final SSL Pretraining Loss: {best_ssl_loss:.4f}")
        # Free up RAM and VRAM from SSL phase to avoid OOM killer
        del full_dataset, full_loader, ssl_optimizer
        torch.cuda.empty_cache()
        import gc; gc.collect()
            
        # === PHASE 2: SUPERVISED FINE-TUNING ===
        logging.info(f"Phase 2: Supervised Fine-Tuning for Fold {fold+1}...")
        # Freeze backbone for first 5 epochs
        for param in model.lstm.parameters():
            param.requires_grad = False
        for param in model.attention.parameters():
            param.requires_grad = False
            
        # Before frozen phase, replace optimizer
        frozen_opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=best_params["lr"], weight_decay=best_params["weight_decay"]
        )
        frozen_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(frozen_opt, T_0=5)
        best_state, best_acc, _ = run_training(
            model, tl, vl, frozen_opt, frozen_sched, crit, scaler, epochs=5, patience=5
        )
        
        model.load_state_dict(best_state)
        # Unfreeze backbone
        for param in model.parameters():
            param.requires_grad = True
            
        # Reinitialize optimizer with differential learning rates for full fine-tuning
        opt = torch.optim.AdamW([
            {"params": model.lstm.parameters(), "lr": best_params["lr"] * 0.1},
            {"params": model.attention.parameters(), "lr": best_params["lr"] * 0.1},
            {"params": model.fc1.parameters()},
            {"params": model.out.parameters()},
        ], lr=best_params["lr"], weight_decay=best_params["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=15, T_mult=2, eta_min=1e-6)

        best_state, best_acc, _ = run_training(
            model, tl, vl, opt, sched, crit, scaler, epochs=95, patience=10
        )
        
        model.load_state_dict(best_state)
        
        # Save fold model
        torch.save(best_state, f"{models_dir}/lstm_fold_{fold}.pt")
        
        # OOF Predictions with TTA (5 augmented passes averaged)
        model.eval()
        oof_probs[eval_idx] = tta_predict(model, vl, device, n_aug=4)

        del model, tl, vl, opt, sched, crit, scaler
        torch.cuda.empty_cache()
        import gc; gc.collect()

    logging.info(f"✅ Deep Ensemble Models saved to {models_dir}")

    # === ENSEMBLE EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true_eval = y_seq[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 Deep Ensemble OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
    
    # Calculate High-Conviction Accuracy
    confidences = np.max(probs_eval, axis=1)
    high_conv_idx = confidences > 0.70
    if np.sum(high_conv_idx) > 0:
        hc_acc = accuracy_score(y_true_eval[high_conv_idx], preds_eval[high_conv_idx])
        logging.info(f"🔥 High-Conviction Accuracy (>0.70 prob): {hc_acc:.4f} (on {np.sum(high_conv_idx)} trades)")
        
    logging.info(f"\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    # Map back original timestamps
    df_preds["timestamp"] = ts_seq
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = f"lstm_{encoder}_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/lstm_{encoder}_ensemble_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    
    logging.info(f"✅ Saved OOF Probabilities mapping to temporal points to {out_file}")
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BNBUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--encoder", type=str, default="ssl")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_lstm_organism(
                symbol=sym, 
                interval=args.interval, 
                seq_len=args.seq_len, 
                encoder=args.encoder,
                n_trials=args.trials,
                n_splits=args.splits
            )
        except Exception:
            logging.error(f"❌ Error training {sym}:", exc_info=True)
