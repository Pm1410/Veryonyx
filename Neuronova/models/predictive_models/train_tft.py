"""
🧬 Temporal Fusion Transformer (TFT) — Classification Organism
===================================================================
State-of-the-art architecture combining:
  • Variable Selection Networks (VSN) — dynamic feature importance per timestep
  • Gated Residual Networks (GRN) — non-linear gated skip connections
  • LSTM Encoder — local temporal momentum extraction
  • Multi-Head Interpretable Attention — long-range regime detection
  • Static Enrichment Layer — conditions on asset-level context

Adapted from the Google Research TFT paper for 3-class classification
(CrossEntropyLoss) instead of the standard quantile regression.

Pipeline: Optuna HPO → Purged CV (embargo) → Deep OOF Ensemble → Meta-Model
"""

import os
import sys
import time
import logging
import warnings
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import optuna

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from models.predictive_models.deep_utils import (
    FocalLoss, AsymmetricFocalLoss, SequenceDataset, get_purged_cv_splits, create_sequences,
    make_loaders, make_class_weights, load_and_fuse_features,
    get_warmup_cosine_scheduler, tta_predict,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
#  PURGED EXPANDING-WINDOW CV (with embargo)
# ============================================================

def get_purged_cv_splits(n_samples, n_splits=5, embargo=32):
    if n_samples < 500:
        return [(np.arange(0, int(n_samples * 0.8)), np.arange(int(n_samples * 0.8), n_samples))]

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


# ============================================================
#  DATASET + SEQUENCING
# ============================================================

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


def create_sequences(X, y, timestamps, seq_len):
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len - 1])
        ts.append(timestamps[i + seq_len - 1])
    return np.array(Xs), np.array(ys), np.array(ts)


# ============================================================
#  TFT ARCHITECTURE — Classification Variant
# ============================================================

class GatedLinearUnit(nn.Module):
    """GLU activation: splits input and applies sigmoid gating."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x) * torch.sigmoid(self.gate(x))


class GatedResidualNetwork(nn.Module):
    """
    GRN: Non-linear processing with gated skip connections.
    Core building block of TFT — used in VSN, enrichment, and output layers.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1, context_dim=None):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.glu = GatedLinearUnit(output_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        # Optional context vector conditioning
        self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None

        # Skip connection projection if dimensions differ
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x, context=None):
        residual = self.skip(x)
        h = self.fc1(x)
        if self.context_fc is not None and context is not None:
            h = h + self.context_fc(context)
        h = self.elu(h)
        h = self.dropout(self.fc2(h))
        h = self.glu(h)
        return self.layer_norm(h + residual)


class VariableSelectionNetwork(nn.Module):
    """
    VSN: Learns per-timestep feature importance weights via softmax gating.
    This is TFT's key innovation for noisy financial data — it aggressively
    prunes irrelevant features dynamically at every time step.
    """
    def __init__(self, input_dim, num_features, hidden_dim, dropout=0.1):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim

        # One GRN per input variable for individual processing
        logging.info(f"VSN modules: {num_features} feature GRNs")
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(1, hidden_dim, hidden_dim, dropout)
            for _ in range(num_features)
        ])

        # Flattened GRN to produce softmax selection weights
        self.selection_grn = GatedResidualNetwork(
            input_dim, hidden_dim, num_features, dropout
        )

    def forward(self, x):
        # x: (batch, seq_len, num_features)
        # Process each feature individually through its own GRN
        processed = []
        for i, grn in enumerate(self.feature_grns):
            feat = x[..., i:i + 1]  # (batch, seq_len, 1)
            processed.append(grn(feat))  # (batch, seq_len, hidden_dim)

        processed = torch.stack(processed, dim=-1)  # (batch, seq_len, hidden_dim, num_features)

        # Compute selection weights
        weights = torch.softmax(self.selection_grn(x), dim=-1)  # (batch, seq_len, num_features)
        weights = weights.unsqueeze(-2)  # (batch, seq_len, 1, num_features)

        # Weighted sum of processed features
        selected = (processed * weights).sum(dim=-1)  # (batch, seq_len, hidden_dim)
        return selected, weights.squeeze(-2)


class InterpretableMultiHeadAttention(nn.Module):
    """
    Interpretable variant of multi-head attention from the TFT paper.
    Uses a shared output projection to make attention weights interpretable.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Single shared output projection for interpretability
        self.out_proj = nn.Linear(self.head_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B, T, _ = q.shape

        Q = self.q_proj(q).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(k).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(v).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scale = self.head_dim ** 0.5
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / scale

        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)  # (B, heads, T, head_dim)

        # Average across heads for interpretability, then project
        attn_output = attn_output.mean(dim=1)  # (B, T, head_dim)
        output = self.out_proj(attn_output)  # (B, T, embed_dim)

        return output, attn_weights.mean(dim=1)  # return averaged attention for interpretation


class TemporalFusionTransformer(nn.Module):
    """
    Full TFT adapted for 3-class classification.

    Architecture Flow:
    1. Input → Variable Selection Network (feature filtering)
    2. VSN output → LSTM Encoder (local temporal patterns)
    3. LSTM output → Gated Skip Connection
    4. Enriched → Interpretable Multi-Head Self-Attention (long-range)
    5. Attention output → GRN + Gate → Classification Head
    """
    def __init__(self, input_dim, params):
        super().__init__()
        hidden_dim = params["hidden_dim"]
        num_heads = params["num_heads"]
        dropout = params["dropout"]
        lstm_layers = params["lstm_layers"]
        num_classes = 3
        
        self.input_ln = nn.LayerNorm(input_dim)
        self.input_drop = nn.Dropout(dropout)

        # 1. Variable Selection Network
        self.vsn = VariableSelectionNetwork(
            input_dim=input_dim,
            num_features=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # 2. LSTM Encoder (local temporal processing)
        self.lstm_encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False  # TFT uses unidirectional for causal reasoning
        )

        # 3. Post-LSTM Gating
        self.post_lstm_gate = GatedLinearUnit(hidden_dim, hidden_dim)
        self.post_lstm_norm = nn.LayerNorm(hidden_dim)

        # 4. Interpretable Multi-Head Attention
        self.self_attention = InterpretableMultiHeadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        self.post_attn_gate = GatedLinearUnit(hidden_dim, hidden_dim)
        self.post_attn_norm = nn.LayerNorm(hidden_dim)

        # 5. Position-wise Feed-Forward
        self.ff_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.ff_norm = nn.LayerNorm(hidden_dim)

        # 6. Classification Head
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        """
        x: (batch, seq_len, input_dim)
        Returns: logits (batch, 3), attention_weights, feature_weights
        """
        x = self.input_drop(self.input_ln(x))
        # 1. Variable Selection — dynamic feature pruning
        vsn_out, feature_weights = self.vsn(x)  # (B, T, H)

        # 2. LSTM Encoder — local temporal dynamics
        lstm_out, _ = self.lstm_encoder(vsn_out)  # (B, T, H)

        # 3. Post-LSTM gated skip connection
        gated = self.post_lstm_gate(lstm_out)
        enriched = self.post_lstm_norm(gated + vsn_out)  # residual from VSN

        # 4. Interpretable Self-Attention — long-range regime detection
        attn_out, attn_weights = self.self_attention(enriched, enriched, enriched)
        gated_attn = self.post_attn_gate(attn_out)
        attn_enriched = self.post_attn_norm(gated_attn + enriched)  # residual

        # 5. Position-wise Feed-Forward
        ff_out = self.ff_grn(attn_enriched)
        ff_out = self.ff_norm(ff_out + attn_enriched)  # residual

        # 6. Temporal aggregation → Classification
        # Use last timestep (causal) for classification
        final_repr = ff_out[:, -1, :]  # (B, H) — last timestep
        logits = self.classifier(self.output_dropout(final_repr))

        return logits


# ============================================================
#  TRAINING ENGINE
# ============================================================

def configure_trainer(model, params, X, y, train_idx, val_idx, class_weights_tensor):
    train_dataset = SequenceDataset(X, y, train_idx)
    val_dataset = SequenceDataset(X, y, val_idx)

    train_loader = DataLoader(
        train_dataset, batch_size=params["batch_size"],
        shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=params["batch_size"] * 2,
        shuffle=False, num_workers=0, pin_memory=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    # Asymmetric Focal Loss: neutral (class 1) gets gamma_pos=0 (pure CE, no focal down-weight),
    # Long/Short get gamma_neg=4 (hard-example focus). neutral_weight=2.0 for selective boost.
    # Replaces CrossEntropyLoss(weight=[1.0, 2.5, 1.0]) which was too blunt.
    criterion = AsymmetricFocalLoss(gamma_pos=0, gamma_neg=4, neutral_weight=2.0)
    scaler = torch.amp.GradScaler('cuda')

    return train_loader, val_loader, optimizer, scheduler, criterion, scaler


def run_training(model, train_loader, val_loader, optimizer, scheduler,
                 criterion, scaler, epochs=30, patience=8):
    best_acc = 0.0
    best_loss = float('inf')
    best_f1 = 0.0
    best_model_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                logits = model(xb)
                loss = criterion(logits.float(), yb)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
                    logits = model(xb)
                    loss = criterion(logits.float(), yb)
                val_loss += loss.item() * xb.size(0)
                val_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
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
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logging.info(f"Early stopping triggered at epoch {epoch+1}")
                break

    return best_model_state, best_acc, best_f1


# ============================================================
#  MAIN TRAINING PIPELINE
# ============================================================

def train_tft_organism(symbol="BTCUSDT", interval="15m", seq_len=60, n_trials=15, n_splits=3):
    logging.info(f"\n🚀 Forging Temporal Fusion Transformer Organism for {symbol} {interval}")

    input_file = f"data/{symbol}/{interval}/labeled_elite.parquet"
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"❌ File not found: {input_file}")

    df = pd.read_parquet(input_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # ── SSL normalization + raw feature fusion (critical for accuracy) ──────
    X_all, y_raw, timestamps_series, df_aligned = load_and_fuse_features(symbol, interval, df)
    timestamps = timestamps_series.values
    input_dim = X_all.shape[1]
    logging.info(f"📊 Input: {len(X_all)} samples × {input_dim} fused features")

    # Create sequences
    X_seq, y_seq, ts_seq = create_sequences(X_all, y_raw, timestamps, seq_len)
    X_seq = X_seq.astype(np.float32)
    y_seq = y_seq.astype(np.int64)
    

    logging.info(f"📐 Generated sequences of length {seq_len}")

    # ── Focal Loss replaces weighted CE ──────────────────────────────────────
    class_weights_t = make_class_weights(y_seq, device)

    # === OPTUNA ARCHITECTURE SEARCH ===
    # Pre-slice data for HPO to drastically reduce search time while preserving distribution
    HPO_MAX_SAMPLES = 25000
    if len(X_seq) > HPO_MAX_SAMPLES:
        X_seq_hpo = X_seq[-HPO_MAX_SAMPLES:]
        y_seq_hpo = y_seq[-HPO_MAX_SAMPLES:]
    else:
        X_seq_hpo = X_seq
        y_seq_hpo = y_seq

    def objective(trial):
        t0 = time.time()
        trial_num = trial.number + 1
        print(f"\n🔬 Trial {trial_num}/{n_trials} started | {time.strftime('%H:%M:%S')}")

        # Wider search space — original [16,32,48] was too small for 111-dim input
        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 96, 128])
        num_heads = trial.suggest_categorical("num_heads", [1, 2, 4])

        # Ensure hidden_dim is divisible by num_heads
        if hidden_dim % num_heads != 0:
            return 0.0

        params = {
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "lstm_layers": 1,  # Force 1 layer for 2x speedup in sequence passing
            "dropout": trial.suggest_float("dropout", 0.3, 0.6),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True),
        }

        # Fast hold-out search (1 split instead of 3) to cut HPO time by ~66%
        splits = get_purged_cv_splits(len(X_seq_hpo), n_splits=1, embargo=seq_len + 20)
        cv_scores = []

        try:
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                fold_start = time.time()

                model = TemporalFusionTransformer(input_dim, params).to(device)
                tl, vl, opt, sched, crit, sc = configure_trainer(
                    model, params, X_seq_hpo, y_seq_hpo, tr_idx, va_idx, class_weights_t
                )
                # Add warmup scheduler on top
                warmup_sched = get_warmup_cosine_scheduler(opt, len(tl), len(tl) * 12)

                _, _, best_f1 = run_training(
                    model, tl, vl, opt, sched, crit, sc,
                    epochs=12, patience=4
                )
                cv_scores.append(best_f1)
                fold_time = time.time() - fold_start
                print(f"  ├─ Search Fold {fold_idx + 1}/{len(splits)} | F1: {best_f1:.4f} | ⏱️ {fold_time:.1f}s")
                
                del model, tl, vl, opt, sched, crit, sc
                torch.cuda.empty_cache()
                import gc; gc.collect()

            mean_f1 = np.mean(cv_scores)
            trial_time = time.time() - t0
            print(f"  └─ Trial {trial_num} done | Mean F1: {mean_f1:.4f} | ⏱️ {trial_time:.1f}s")
            return mean_f1
        except Exception as e:
            if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                logging.warning(f"OOM with batch_size {params['batch_size']}, pruning trial.")
                torch.cuda.empty_cache()
                import gc; gc.collect()
                raise optuna.TrialPruned()
            raise e

    logging.info(f"Starting TFT Architecture Search | {n_trials} trials × 1 search fold...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    # Re-validate divisibility
    if best_params["hidden_dim"] % best_params["num_heads"] != 0:
        best_params["num_heads"] = 1

    # Add non-tuned params
    best_params["batch_size"] = best_params.get("batch_size", 128)
    best_params["weight_decay"] = best_params.get("weight_decay", 1e-3)
    best_params["lstm_layers"] = 1

    logging.info(f"🏆 Best TFT Architecture:\n{json.dumps(best_params, indent=4)}")

    # === DEEP OOF ENSEMBLING ===
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=seq_len + 20)
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/tft_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    
    # Save architecture params for live inference
    best_params["input_dim"] = input_dim
    best_params["seq_len"] = seq_len
    with open(f"{models_dir}/tft_params.json", "w") as f:
        json.dump(best_params, f, indent=4)

    oof_probs = np.zeros((len(X_seq), 3))

    for fold, (tr_idx, va_idx) in enumerate(splits):
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        fold_start = time.time()
        print(f"\n📂 Final Fold {fold + 1}/{n_splits} | {time.strftime('%H:%M:%S')}")

        model = TemporalFusionTransformer(input_dim, best_params).to(device)
        tl, vl, opt, sched, crit, sc = configure_trainer(
            model, best_params, X_seq, y_seq, tr_idx, va_idx, class_weights_t
        )

        logging.info(f"Training TFT Fold {fold + 1}/{n_splits}...")
        best_state, best_acc, best_loss = run_training(
            model, tl, vl, opt, sched, crit, sc,
            epochs=60, patience=10  # middle ground
        )

        model.load_state_dict(best_state)
        torch.save(best_state, f"{models_dir}/tft_fold_{fold}.pt")

        # OOF Predictions with TTA (5 augmented passes averaged)
        model.eval()
        fold_probs = tta_predict(model, vl, device, n_aug=4)
        oof_probs[va_idx] = fold_probs

        fold_time = time.time() - fold_start
        fold_f1 = f1_score(y_seq[va_idx], np.argmax(fold_probs, axis=1), average='macro')
        print(f"  └─ Fold {fold + 1} done | Acc: {best_acc:.4f} | F1: {fold_f1:.4f} | Loss: {best_loss:.4f} | ⏱️ {fold_time:.1f}s")
        
        del model, tl, vl, opt, sched, crit, sc
        torch.cuda.empty_cache()
        import gc; gc.collect()

    logging.info(f"✅ TFT Ensemble Models saved to {models_dir}")

    # Features are SSL encoded, so no scaler is saved.
    logging.info(f"✅ Features are pre-encoded SSL representations.")

    # === ENSEMBLE EVALUATION ===
    eval_idx_all = np.concatenate([idx for _, idx in splits])
    y_true = y_seq[eval_idx_all]
    probs = oof_probs[eval_idx_all]
    preds = np.argmax(probs, axis=1)

    logging.info(f"\n--- 💯 TFT Deep Ensemble OOF Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true, preds):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true, probs, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true, preds, average='macro'):.4f}")
    
    # Calculate High-Conviction Accuracy
    confidences = np.max(probs, axis=1)
    high_conv_idx = confidences > 0.70
    if np.sum(high_conv_idx) > 0:
        hc_acc = accuracy_score(y_true[high_conv_idx], preds[high_conv_idx])
        logging.info(f"🔥 High-Conviction Accuracy (>0.70 prob): {hc_acc:.4f} (on {np.sum(high_conv_idx)} trades)")
        
    logging.info(f"\n{classification_report(y_true, preds, zero_division=0)}")

    # === SAVE OOF PREDICTIONS ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = ts_seq
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "tft_ensemble"

    pred_out_path = f"data/processed/{symbol}/{interval}/soft_preds"
    os.makedirs(pred_out_path, exist_ok=True)
    out_file = f"{pred_out_path}/tft_ensemble_oof.parquet"
    df_preds.to_parquet(out_file, index=False)
    logging.info(f"✅ Saved TFT OOF Predictions to {out_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train TFT Classification Organism")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--seq_len", type=int, default=60, help="Sequence length (60=15h of 15m bars)")
    parser.add_argument("--trials", type=int, default=8, help="Optuna trials")
    parser.add_argument("--splits", type=int, default=3, help="Purged CV folds (3 = balanced for TFT speed)")
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            train_tft_organism(
                symbol=sym,
                interval=args.interval,
                seq_len=args.seq_len,
                n_trials=args.trials,
                n_splits=args.splits
            )
        except Exception:
            logging.error(f"❌ Error training TFT for {sym}:", exc_info=True)
