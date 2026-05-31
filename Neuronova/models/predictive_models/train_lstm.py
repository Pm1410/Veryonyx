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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

warnings.filterwarnings("ignore")

# === Dataset & CV ===
class SequenceDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        if y is not None:
            self.y = torch.tensor(y, dtype=torch.long)
        else:
            self.y = None
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): 
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]

def create_sequences(X, y, timestamps, seq_len):
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
        ts.append(timestamps[i+seq_len])
    return np.array(Xs), np.array(ys), np.array(ts)

def get_purged_cv_splits(n_samples, n_splits=5, embargo=40):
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

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x) # lstm_out: (batch, seq, units*2)
        
        # Self-attention over LSTM outputs
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Residual + Norm
        x_att = self.norm(lstm_out + self.dropout(attn_out))
        
        # Global Average Pooling across the temporal dimension
        x_pooled = torch.mean(x_att, dim=1) 
        
        x_fc = self.relu(self.fc1(x_pooled))
        x_fc = self.dropout(x_fc)
        return self.out(x_fc)

# === Core Training Logic ===
def configure_trainer(model, params, X_tr, y_tr, X_va, y_va, class_weights_tensor=None):
    train_dataset = SequenceDataset(X_tr, y_tr)
    val_dataset = SequenceDataset(X_va, y_va)
    
    # Stratified/Weighted Sampling to handle severe imbalances
    sample_weight = compute_sample_weight("balanced", y_tr)
    sampler = WeightedRandomSampler(sample_weight, len(sample_weight))

    train_loader = DataLoader(
        train_dataset, 
        batch_size=params["batch_size"], 
        sampler=sampler, 
        num_workers=2, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=params["batch_size"]*2, 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    # Cosine Annealing with Warm Restarts to aggressively pop out of sharp local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-6)
    
    if class_weights_tensor is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()
        
    scaler = torch.amp.GradScaler('cuda') # Mixed precision
    return train_loader, val_loader, optimizer, scheduler, criterion, scaler

def run_training(model, train_loader, val_loader, optimizer, scheduler, criterion, scaler, epochs=30, patience=8):
    best_acc = 0.0
    best_loss = float('inf')
    best_model_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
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
                xb, yb = xb.to(device), yb.to(device)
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

        if val_loss < best_loss:
            best_loss = val_loss
            best_acc = acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
                
    return best_model_state, best_acc, best_loss

def train_lstm_organism(symbol="BTCUSDT", interval="15m", seq_len=30, encoder="ssl", n_trials=20, n_splits=4):
    logging.info(f"\n🚀 Forging Limit-Pushing Deep LSTM Organism ({encoder.upper()} features) for {symbol} {interval}")

    input_file = f"data/{symbol}/{interval}/labeled.parquet"
    encoded_path = f"models/trained/Assets/{symbol}/{interval}/Representation Learning/ssl_encoder/encoder_{symbol}_{interval}_features.npy"
    if not os.path.exists(encoded_path):
        raise FileNotFoundError(f"❌ Encoded file not found: {encoded_path}")
        
    df = pd.read_parquet(input_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
    X_all = np.load(encoded_path)
    # Match the end lengths due to any rolling window drops in initial parquet
    df = df.iloc[-len(X_all):].reset_index(drop=True)
    df = df[df["target"].isin([0, 1, 2])].reset_index(drop=True)
    X_all = X_all[-len(df):]
    timestamps = df["timestamp"].reset_index(drop=True)
    y_raw = df["target"].astype(int).reset_index(drop=True)

    X_seq, y_seq, ts_seq = create_sequences(X_all, y_raw.values, timestamps, seq_len)
    logging.info(f"Generated {len(X_seq)} sequences of length {seq_len} with {X_seq.shape[2]} features.")
    
    # Calculate global class weights for Focal/CE Loss
    c_weights = compute_sample_weight("balanced", y_seq)
    classes = np.unique(y_seq)
    class_weight_dict = dict(zip(classes, [np.mean(c_weights[y_seq == c]) for c in classes]))
    class_weights_t = torch.tensor([class_weight_dict.get(i, 1.0) for i in range(3)], dtype=torch.float32).to(device)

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
            "heads": trial.suggest_categorical("heads", [4, 8, 16]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "fc_units": trial.suggest_categorical("fc_units", [32, 64, 128]),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        }
        
        # Ensure embedding dim is divisible by heads (units * 2 because bidirectional)
        embed_dim = params["units"] * 2
        if embed_dim % params["heads"] != 0:
            return 0.0 # invalid architectural combo

        # Fast hold-out setup for tuning
        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=seq_len + 20)
        cv_scores = []
        
        for tr_idx, va_idx in splits:
            X_tr, y_tr = X_seq_hpo[tr_idx], y_seq_hpo[tr_idx]
            X_va, y_va = X_seq_hpo[va_idx], y_seq_hpo[va_idx]
            
            model = LSTMAttentionClassifier(X_seq.shape[2], params).to(device)
            tl, vl, opt, sched, crit, scaler = configure_trainer(
                model, params, X_tr, y_tr, X_va, y_va, class_weights_tensor=class_weights_t
            )
            
            best_state, best_acc, _ = run_training(model, tl, vl, opt, sched, crit, scaler, epochs=10, patience=2)
            cv_scores.append(best_acc)
            
        return np.mean(cv_scores)

    logging.info(f"Starting Optuna Architecture Search ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    if (best_params["units"] * 2) % best_params["heads"] != 0:
         best_params["heads"] = 4 
    
    logging.info(f"🏆 Best LSTM Architecture Params Found:\n{best_params}")

    # === DEEP OOF ENSEMBLING + FINAL TRAINING ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=seq_len + 20)
    
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/lstm_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    
    oof_probs = np.zeros((len(X_seq), 3))
    valid_eval_indices = []
    trained_models = []

    # Save architecture params for live inference
    best_params["input_dim"] = X_seq.shape[2]
    best_params["seq_len"] = seq_len
    with open(f"{models_dir}/lstm_params.json", "w") as f:
        json.dump(best_params, f, indent=4)

    for fold, (train_idx, eval_idx) in enumerate(splits):
        valid_eval_indices.extend(eval_idx)
        X_tr, y_tr = X_seq[train_idx], y_seq[train_idx]
        X_va, y_va = X_seq[eval_idx], y_seq[eval_idx]
        
        model = LSTMAttentionClassifier(X_seq.shape[2], best_params).to(device)
        tl, vl, opt, sched, crit, scaler = configure_trainer(
            model, best_params, X_tr, y_tr, X_va, y_va, class_weights_tensor=class_weights_t
        )
        
        logging.info(f"Training Deep Fold {fold+1}/{n_splits}...")
        best_state, best_acc, _ = run_training(
            model, tl, vl, opt, sched, crit, scaler, epochs=25, patience=5
        )
        
        model.load_state_dict(best_state)
        trained_models.append(model)
        
        # Save fold model
        torch.save(best_state, f"{models_dir}/lstm_fold_{fold}.pt")
        
        # OOF Predictions
        model.eval()
        fold_probs = []
        with torch.no_grad():
            for xb, _ in vl:
                xb = xb.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(xb)
                fold_probs.append(torch.softmax(out, dim=1).cpu().numpy())
        fold_probs = np.concatenate(fold_probs)
        oof_probs[eval_idx] = fold_probs

    logging.info(f"✅ Deep Ensemble Models saved to {models_dir}")

    # === ENSEMBLE EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true_eval = y_seq[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\n--- 💯 Deep Ensemble OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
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
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--encoder", type=str, default="ssl")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--splits", type=int, default=4)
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
