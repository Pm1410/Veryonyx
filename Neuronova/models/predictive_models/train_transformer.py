import os
import joblib
import optuna
import torch
import logging
import traceback
import json
import numpy as np
import pandas as pd
from datetime import datetime
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight

# === Init ===
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Add safety_validation to path for adversarial_wrapper
SAFETY_DIR = os.path.join(PROJECT_ROOT, "models", "safety_validation")
if SAFETY_DIR not in sys.path:
    sys.path.insert(0, SAFETY_DIR)

os.chdir(PROJECT_ROOT)
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] ⚡ %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# pyrefly: ignore [missing-import]
from models.predictive_models.deep_utils import (
    FocalLoss, AsymmetricFocalLoss, get_purged_cv_splits, create_sequences,
    make_loaders, make_class_weights, load_and_fuse_features,
    tta_predict,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

# === Utils ===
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

class SequenceDataset(Dataset):
    def __init__(self, X, y=None, indices=None):
        self.X = X
        self.y = y
        self.indices = indices if indices is not None else np.arange(len(X))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x_val = torch.as_tensor(self.X[real_idx], dtype=torch.float32)
        if self.y is not None:
            return x_val, torch.as_tensor(self.y[real_idx], dtype=torch.long)
        return x_val

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, seq_len, params):
        super().__init__()
        embed_dim = params["embed_dim"]
        num_heads = params["num_heads"]
        ff_dim = params["ff_dim"]
        num_layers = params["num_layers"]
        dropout = params["dropout"]
        
        self.input_ln = nn.LayerNorm(input_dim)
        self.input_drop = nn.Dropout(dropout)

        self.embed = nn.Linear(input_dim, embed_dim)
        self.pos_enc = PositionalEncoding(embed_dim, max_len=seq_len+10, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3)
        )
        self.latent_proj = nn.Linear(embed_dim, 32) # Export 32 features for Meta-King

    def forward(self, x, return_latents=False):
        x = self.input_drop(self.input_ln(x))
        x = self.embed(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        logits = self.fc(x)
        if return_latents:
            return logits, self.latent_proj(x)
        return logits

def create_sequences(X, y, timestamps, seq_len):
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len - 1])
        ts.append(timestamps[i + seq_len - 1])
    return np.array(Xs), np.array(ys), np.array(ts)

# === Training Core ===
def run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, epochs, patience):
    best_loss = float('inf')
    best_f1 = 0.0
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        nan_detected = False
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model(xb)
                loss = criterion(out.float(), yb)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            loss_val = loss.item()
            if np.isnan(loss_val) or np.isinf(loss_val):
                logging.warning(f"⚠️ Train loss is NaN/inf at epoch {epoch+1}. Stopping early to prevent NaN propagation.")
                nan_detected = True
                break
            train_loss += loss_val * xb.size(0)

        if nan_detected:
            break

        scheduler.step()
        train_loss /= len(train_loader.dataset)
        
        if epoch == 0 and train_loss < 0.01:
            logging.warning(f"⚠️ Suspiciously low train loss {train_loss:.4f} — adversarial wrapper may be broken")

        # Eval Tracking
        model.eval()
        val_loss = 0.0
        preds_all, targets_all = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                val_loss += loss.item() * xb.size(0)
                preds_all.append(torch.argmax(out, dim=1).cpu().numpy())
                targets_all.append(yb.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        
        if np.isnan(val_loss) or np.isinf(val_loss):
            logging.warning(f"⚠️ Validation loss is NaN/inf at epoch {epoch+1}. Stopping early.")
            break
            
        f1 = f1_score(np.concatenate(targets_all), np.concatenate(preds_all), average="macro")
        
        logging.info(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | F1: {f1:.4f} | Wait: {wait}/{patience}")

        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_loss = val_loss
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logging.info(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    return best_state, best_loss


def train_transformer_organism(symbol="BTCUSDT", interval="15m", seq_len=96, n_trials=8, n_splits=3):
    logging.info(f"\n🚀 Forging Limit-Pushing SSL Transformer (Adv) Deep Ensemble for {symbol}-{interval}")

    base = "."
    LABEL_FILE = f"{base}/data/{symbol}/{interval}/labeled_elite.parquet"

    if not os.path.exists(LABEL_FILE):
        logging.error(f"❌ Required data missing. Ensure SSL pretraining ran.")
        return

    df = pd.read_parquet(LABEL_FILE)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # ── SSL normalization + raw feature fusion ─────────────────────────────────
    X_all, y_raw, timestamps_series, _ = load_and_fuse_features(symbol, interval, df)
    timestamps = timestamps_series.values
    X_seq, y_seq, ts_seq = create_sequences(X_all, y_raw, timestamps, seq_len)
    X_seq = X_seq.astype(np.float32)
    y_seq = y_seq.astype(np.int64)



    # ── Focal Loss ───────────────────────────────────────────────────────────
    # Asymmetric Focal Loss: neutral (class 1) gets gamma_pos=0 (pure CE),
    # Long/Short get gamma_neg=4 (hard-example focus). neutral_weight=2.0.
    criterion = AsymmetricFocalLoss(gamma_pos=0, gamma_neg=4, neutral_weight=1.0)

    # === OPTUNA ARCHITECTURE TUNING ===
    HPO_MAX_SAMPLES = 25000
    if len(X_seq) > HPO_MAX_SAMPLES:
        X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
        y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
    else:
        X_seq_hpo = X_seq
        y_seq_hpo = y_seq



    logging.info(f"Starting SSL Transformer Architecture Search ({n_trials} trials)...")
    # FIXED: maximize accuracy, not minimize loss (loss can decrease while acc stagnates)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))

    def objective(trial):
        params = {
            "embed_dim": trial.suggest_categorical("embed_dim", [64, 128, 256]),
            "num_heads": trial.suggest_categorical("num_heads", [2, 4, 8]),
            "ff_dim": trial.suggest_categorical("ff_dim", [128, 256, 512]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.3, 0.6),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512])
        }
        adv_epsilon = trial.suggest_float("adv_epsilon", 0.005, 0.05)

        HPO_MAX_SAMPLES = 25000
        if len(X_seq) > HPO_MAX_SAMPLES:
            X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
            y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
        else:
            X_seq_hpo, y_seq_hpo = X_seq, y_seq

        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=32 + seq_len)
        cv_accs = []

        for tr_idx, va_idx in splits:
            train_loader = DataLoader(SequenceDataset(X_seq_hpo, y_seq_hpo, tr_idx), batch_size=params["batch_size"], shuffle=True, num_workers=0)
            val_loader = DataLoader(SequenceDataset(X_seq_hpo, y_seq_hpo, va_idx), batch_size=params["batch_size"]*2, num_workers=0)

            model = TransformerClassifier(X_seq.shape[2], seq_len, params).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
            scaler = torch.amp.GradScaler('cuda')

            # FIXED: 20 epochs in HPO (was 10 — too short to distinguish architectures)
            best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, epochs=20, patience=5)

            if best_state is None:
                raise optuna.TrialPruned()

            # Return accuracy, not loss
            model.load_state_dict(best_state)
            model.eval()
            preds, targs = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    preds.append(torch.argmax(model(xb.to(device)), 1).cpu().numpy())
                    targs.append(yb.numpy())
            f1 = f1_score(np.concatenate(targs), np.concatenate(preds), average="macro")
            cv_accs.append(f1)
            
            del model, train_loader, val_loader, optimizer, scheduler, scaler
            torch.cuda.empty_cache()
            import gc; gc.collect()

        return np.mean(cv_accs)

    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_adv_epsilon = best_params.pop("adv_epsilon")
    logging.info(f"🏆 Best SSL Transformer Architecture:\n{best_params}\n{best_adv_epsilon=}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=32 + seq_len)
    
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/transformer_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    
    # Save architecture params for live inference
    # Note: best_adv_epsilon was popped, but we don't need it for inference.
    best_params["input_dim"] = X_seq.shape[2]
    best_params["seq_len"] = seq_len
    with open(f"{models_dir}/transformer_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
    
    oof_probs = np.zeros((len(X_seq), 3))
    oof_latents = np.zeros((len(X_seq), 32))
    valid_eval_indices = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        valid_eval_indices.extend(va_idx)
        
        train_loader = DataLoader(SequenceDataset(X_seq, y_seq, tr_idx), batch_size=best_params["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(SequenceDataset(X_seq, y_seq, va_idx), batch_size=best_params["batch_size"]*2, num_workers=0)

        model = TransformerClassifier(X_seq.shape[2], seq_len, best_params).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        scaler = torch.amp.GradScaler('cuda')

        logging.info(f"Training Transformer Sequence Fold {fold+1}/{n_splits}...")
        best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, epochs=95, patience=10)
        
        if best_state is None:
            logging.error(f"❌ Transformer exploded/failed on Fold {fold+1}, bypassing...")
            continue

        model.load_state_dict(best_state)
        torch.save(best_state, f"{models_dir}/transformer_fold_{fold}.pt")
        
        # OOF Inference with TTA (5 augmented passes averaged)
        model.eval()
        oof_probs[va_idx] = tta_predict(model, val_loader, device, n_aug=4)

        # Latent extraction (single pass — TTA doesn't apply to representations)
        fold_latents = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device)
                with torch.amp.autocast('cuda'):
                    _, latents = model(xb, return_latents=True)
                fold_latents.append(latents.cpu().numpy())
        oof_latents[va_idx] = np.concatenate(fold_latents)
        
        del model, train_loader, val_loader, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
        import gc; gc.collect()

    logging.info(f"✅ Deep Sequence Models saved to {models_dir}")

    # === EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true_eval = y_seq[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 SSL Transformer OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    
    # Calculate High-Conviction Accuracy
    confidences = np.max(probs_eval, axis=1)
    high_conv_idx = confidences > 0.70
    if np.sum(high_conv_idx) > 0:
        hc_acc = accuracy_score(y_true_eval[high_conv_idx], preds_eval[high_conv_idx])
        logging.info(f"🔥 High-Conviction Accuracy (>0.70 prob): {hc_acc:.4f} (on {np.sum(high_conv_idx)} trades)")
        
    logging.info(f"\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    # columns: prob_down, prob_neutral, prob_up, latent_0...latent_31
    prob_cols = ["prob_down", "prob_neutral", "prob_up"]
    latent_cols = [f"latent_{i}" for i in range(32)]
    
    df_probs = pd.DataFrame(oof_probs, columns=prob_cols)
    df_latents = pd.DataFrame(oof_latents, columns=latent_cols)
    
    df_preds = pd.concat([df_probs, df_latents], axis=1)
    df_preds["timestamp"] = ts_seq
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "transformer_ssl_adv_ensemble"

    pred_out_path = f"{base}/data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/transformer_ssl_adv_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    
    logging.info(f"✅ Saved Deep OOF SSL Transformer Probs to {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BNBUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--seq_len", type=int, default=96, help="Sequence length (96=24h of 15m bars)")
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_transformer_organism(sym, args.interval, seq_len=args.seq_len, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}", exc_info=True)
