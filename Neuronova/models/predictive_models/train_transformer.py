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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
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

from adversarial_wrapper import AdversarialTrainer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, seq_len, params):
        super().__init__()
        embed_dim = params["embed_dim"]
        num_heads = params["num_heads"]
        ff_dim = params["ff_dim"]
        num_layers = params["num_layers"]
        dropout = params["dropout"]

        self.embed = nn.Linear(input_dim, embed_dim)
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
        x = self.embed(x)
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
        ys.append(y[i + seq_len])
        ts.append(timestamps[i + seq_len])
    return np.array(Xs), np.array(ys), np.array(ts)

# === Training Core ===
def run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, adv_wrapper, epochs, patience):
    best_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Mixed Precision specifically disabled inside standard Adversarial wrapper unless modified natively, doing standard AMP around model backward
            
            # The adversarial_wrapper.py trains dynamically, we perform standard steps if it fails
            try:
                loss = adv_wrapper.train_step(xb, yb, optimizer, criterion)
            except:
                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
            train_loss += loss.item() if hasattr(loss, "item") else loss

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        # Eval Tracking
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
                
    return best_state, best_loss


def train_transformer_organism(symbol="BTCUSDT", interval="15m", seq_len=30, n_trials=15, n_splits=4):
    logging.info(f"\n🚀 Forging Limit-Pushing SSL Transformer (Adv) Deep Ensemble for {symbol}-{interval}")

    base = "."
    LABEL_FILE = f"{base}/data/{symbol}/{interval}/labeled.parquet"
    SSL_FEATURES = f"{base}/models/trained/Assets/{symbol}/{interval}/Representation Learning/ssl_encoder/encoder_{symbol}_{interval}_features.npy"
    
    if not os.path.exists(SSL_FEATURES) or not os.path.exists(LABEL_FILE):
        logging.error(f"❌ Required data missing. Ensure SSL pretraining ran.")
        return

    df = pd.read_parquet(LABEL_FILE)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["target"].isin([0, 1, 2])].reset_index(drop=True)
    X_all = np.load(SSL_FEATURES)

    if len(df) > len(X_all):
        df = df.iloc[-len(X_all):].reset_index(drop=True)
    elif len(df) < len(X_all):
        X_all = X_all[-len(df):]

    y_raw = df["target"].astype(int).values
    timestamps = df["timestamp"].values

    X_seq, y_seq, ts_seq = create_sequences(X_all, y_raw, timestamps, seq_len)
    
    # Class weights logically derived across timeline
    class_weights = compute_sample_weight("balanced", y_seq)
    cw_dict = {c: np.mean(class_weights[y_seq == c]) for c in np.unique(y_seq)}
    criterion_weights = torch.tensor([cw_dict.get(i, 1.0) for i in range(3)], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=criterion_weights)

    # === OPTUNA ARCHITECTURE TUNING ===
    HPO_MAX_SAMPLES = 25000
    if len(X_seq) > HPO_MAX_SAMPLES:
        X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
        y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
    else:
        X_seq_hpo = X_seq
        y_seq_hpo = y_seq

    def objective(trial):
        params = {
            "embed_dim": trial.suggest_categorical("embed_dim", [64, 128, 256]),
            "num_heads": trial.suggest_categorical("num_heads", [2, 4, 8]), # Enforced divisible bounds
            "ff_dim": trial.suggest_categorical("ff_dim", [128, 256, 512]),
            "num_layers": trial.suggest_int("num_layers", 2, 4),
            "dropout": trial.suggest_float("dropout", 0.1, 0.4),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [256, 512])
        }
        adv_epsilon = trial.suggest_float("adv_epsilon", 0.005, 0.05)

        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=20)
        cv_losses = []

        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_seq_hpo[tr_idx], y_seq_hpo[tr_idx]
            X_va, y_va = X_seq_hpo[va_idx], y_seq_hpo[va_idx]

            sw = compute_sample_weight("balanced", y_tr)
            train_loader = DataLoader(SequenceDataset(X_tr, y_tr), batch_size=params["batch_size"], sampler=WeightedRandomSampler(sw, len(sw)))
            val_loader = DataLoader(SequenceDataset(X_va, y_va), batch_size=params["batch_size"]*2)

            model = TransformerClassifier(X_seq.shape[2], seq_len, params).to(device)
            adv_wrapper = AdversarialTrainer(model, epsilon=adv_epsilon, alpha=0.7)
            optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
            scaler = torch.amp.GradScaler('cuda')

            best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, adv_wrapper, epochs=8, patience=2)
            cv_losses.append(val_loss)

        return np.mean(cv_losses)

    logging.info(f"Starting SSL Transformer Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_adv_epsilon = best_params.pop("adv_epsilon")
    logging.info(f"🏆 Best SSL Transformer Architecture:\n{best_params}\n{best_adv_epsilon=}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=20)
    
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
        X_tr, y_tr = X_seq[tr_idx], y_seq[tr_idx]
        X_va, y_va = X_seq[va_idx], y_seq[va_idx]
        
        sw = compute_sample_weight("balanced", y_tr)
        train_loader = DataLoader(SequenceDataset(X_tr, y_tr), batch_size=best_params["batch_size"], sampler=WeightedRandomSampler(sw, len(sw)))
        val_loader = DataLoader(SequenceDataset(X_va, y_va), batch_size=best_params["batch_size"]*2)

        model = TransformerClassifier(X_seq.shape[2], seq_len, best_params).to(device)
        adv_wrapper = AdversarialTrainer(model, epsilon=best_adv_epsilon, alpha=0.7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        scaler = torch.amp.GradScaler('cuda')

        logging.info(f"Training Adv Transformer Sequence Fold {fold+1}/{n_splits}...")
        best_state, val_loss = run_training(model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, adv_wrapper, epochs=20, patience=4)
        
        model.load_state_dict(best_state)
        torch.save(best_state, f"{models_dir}/transformer_fold_{fold}.pt")
        
        # OOF Inference
        model.eval()
        fold_probs = []
        fold_latents = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device)
                with torch.amp.autocast('cuda'):
                    logits, latents = model(xb, return_latents=True)
                fold_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
                fold_latents.append(latents.cpu().numpy())
        
        oof_probs[va_idx] = np.concatenate(fold_probs)
        oof_latents[va_idx] = np.concatenate(fold_latents)

    logging.info(f"✅ Deep Sequence Models saved to {models_dir}")

    # === EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true_eval = y_seq[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 SSL Transformer OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval):.4f}")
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
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_transformer_organism(sym, args.interval, n_trials=args.trials, n_splits=args.splits)
        except Exception as e:
            logging.error(f"❌ Error training {sym}: {e}", exc_info=True)
