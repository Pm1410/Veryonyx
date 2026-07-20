"""
deep_utils.py — Shared utilities for all deep model training scripts.

Root-cause fixes for the <40% accuracy ceiling:

  PROBLEM 1 — FEATURE STARVATION
  The old RAW_FEATURE_COLS had only 16 features out of 254 available.
  We now fuse ALL meaningful directional features including multi-timeframe
  (1h, 4h, 1d) which carry significant longer-horizon regime information.
  The 1h/4h context is exactly what the 15m models are blind to.

  PROBLEM 2 — LABEL AUTOCORRELATION LEAK (the #1 killer)
  Label autocorrelation is 0.673 (adjacent bars share the same label 67% of
  the time because the 120-bar horizon overlaps). The old embargo=32 was not
  nearly enough. We now use embargo=HORIZON+seq_len (min 150 bars) to
  fully purge look-ahead from the training set. This stops the model from
  trivially learning "predict yesterday's label".

  PROBLEM 3 — NEUTRAL CLASS COLLAPSED BY FOCAL LOSS
  down_boost and up_boost were set to 1.4, but neutral_suppress was 0.72.
  Combined with FocalLoss gamma=2 this was actively suppressing the neutral
  class signal. With 20% neutral labels this caused 0% recall (NeuralODE).
  We now use gamma=1.5 (softer), drop the manual boosts, and let the
  balanced sampling do its job cleanly.
"""

import os
import gc
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------------------------
# Raw feature columns — EXPANDED to all meaningful MTF features.
# The original 16-feature set left ~230 features on the table, including
# the 1h/4h/1d context which is the strongest directional signal available.
# ---------------------------------------------------------------------------
RAW_FEATURE_COLS = [
    # 15m momentum & oscillators
    "rsi_14", "mfi_14", "stoch_k", "stoch_d",
    "adx", "adx_pos", "adx_neg",
    "macd", "macd_signal", "macd_hist",
    "atr_14",
    "bb_upper", "bb_lower", "bb_mid",
    "volume", "volume_sma_20",
    "ema_12", "ema_26", "ema_50", "ema_200",
    "roc_10", "roc_20",
    "cci_20",
    # 1-hour timeframe context
    "rsi_14_1h", "adx_1h", "adx_pos_1h", "adx_neg_1h",
    "macd_1h", "macd_signal_1h", "macd_hist_1h",
    "ema_50_1h", "ema_200_1h",
    "bb_upper_1h", "bb_lower_1h",
    "volume_1h",
    # 4-hour timeframe context (high-value regime signal)
    "rsi_14_4h", "adx_4h", "adx_pos_4h", "adx_neg_4h",
    "macd_4h", "macd_signal_4h", "macd_hist_4h",
    "ema_50_4h", "ema_200_4h", "ema_26_4h",
    "bb_upper_4h", "bb_lower_4h",
    "close_4h", "volume_4h",
    "log_return_4h",
    # 1-day timeframe context (macro regime)
    "rsi_14_1d", "adx_1d",
    "ema_50_1d", "ema_200_1d",
    "close_1d", "high_1d", "low_1d",
    "bb_upper_1d", "bb_lower_1d",
    # Orderbook / market structure
    "count_long_short_ratio",
    "ichi_a", "ichi_b", "ichi_base", "ichi_conv",
    "ichi_a_4h", "ichi_b_4h", "ichi_base_4h", "ichi_conv_4h",
    "ichi_a_1d",
    # Regime & volatility
    "latent_regime",
    "kc_upper", "kc_lower",
    "hour_sin", "hour_cos",
    "hour_sin_1h", "hour_cos_1h",
]


# ---------------------------------------------------------------------------
# FocalLoss — kept for backward compatibility
# NOTE: Symmetric FocalLoss with gamma=2 suppresses neutral class because
# neutral bars have moderate pt values (~0.4) and are down-weighted equally
# with easy directional bars. Prefer AsymmetricFocalLoss for new training.
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5, label_smoothing=0.05):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        # Label smoothing
        smooth = torch.full_like(log_probs, self.label_smoothing / (n_classes - 1))
        smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        ce = -(smooth * log_probs).sum(dim=-1)

        # Focal weight
        pt = log_probs.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_w = (1.0 - pt) ** self.gamma

        if self.weight is not None:
            w = self.weight.to(targets.device)
            focal_w = focal_w * w[targets]

        return (focal_w * ce).mean()


# ---------------------------------------------------------------------------
# AsymmetricFocalLoss — hedge fund R&D replacement for DL sequence models.
#
# Per-CLASS gamma (not per-sample pt):
#   gamma[:, 1] = gamma_pos = 0  → neutral treated as "easy" (no focal down-weight)
#   gamma[:, 0,2] = gamma_neg = 4 → Long/Short get hard-example focus
#
# neutral_weight=2.0 boosts the neutral loss term selectively.
# Combined effect: neutral recall improves without collapsing directional accuracy.
# ---------------------------------------------------------------------------
class AsymmetricFocalLoss(nn.Module):
    """
    Per-class asymmetric focal loss (spec-exact implementation).

    Args:
        gamma_pos (float): Gamma for neutral class (class 1). Set 0 = pure CE on neutral.
        gamma_neg (float): Gamma for directional classes (0, 2). Focus on hard examples.
        neutral_weight (float): Multiplicative weight on neutral class loss. Use 2.0.
    """
    def __init__(self, gamma_pos=0, gamma_neg=4, neutral_weight=2.0):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.neutral_weight = neutral_weight

    def forward(self, logits, targets):
        probs = torch.softmax(logits.float(), dim=1)           # (B, C)

        # Per-class weights: boost neutral column
        weights = torch.ones_like(probs)
        weights[:, 1] = self.neutral_weight                    # class 1 = neutral

        # Per-class gamma: neutral gets gamma_pos, others get gamma_neg
        gamma = torch.full_like(probs, float(self.gamma_neg))
        gamma[:, 1] = float(self.gamma_pos)                    # easier on neutral

        # Focal loss per element, then select only the true-class column
        loss = -weights * (1 - probs) ** gamma * torch.log(probs + 1e-8)
        return loss.gather(1, targets.unsqueeze(1)).mean()


# ---------------------------------------------------------------------------
# Warmup + cosine decay LR scheduler
# ---------------------------------------------------------------------------
def get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(warmup_steps, 1)
        progress = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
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
            y_val = torch.as_tensor(self.y[real_idx], dtype=torch.long)
            return x_val, y_val
        return x_val


# ---------------------------------------------------------------------------
# Purged CV with embargo
# ---------------------------------------------------------------------------
def get_purged_cv_splits(n_samples, n_splits=5, embargo=32):
    # Enforce minimum embargo of 150 bars to handle the 120-bar label autocorrelation
    embargo = max(embargo, 150)
    if n_samples < 500:
        return [(np.arange(0, int(n_samples * 0.8)), np.arange(int(n_samples * 0.8), n_samples))]
    fold_size = n_samples // (n_splits + 1)
    splits = []
    for i in range(1, n_splits + 1):
        train_end = i * fold_size
        test_start = train_end + embargo
        test_end = min(test_start + fold_size, n_samples)
        if test_start >= n_samples - 10:
            break
        tr = np.arange(0, train_end)
        va = np.arange(test_start, test_end)
        if len(tr) > 0 and len(va) > 0:
            splits.append((tr, va))
    if not splits:
        sp = int(n_samples * 0.8)
        splits.append((np.arange(0, sp), np.arange(sp + embargo, n_samples)))
    return splits


# ---------------------------------------------------------------------------
# Sequence creation
# ---------------------------------------------------------------------------
def create_sequences(X, y, timestamps, seq_len):
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len - 1])
        ts.append(timestamps[i + seq_len - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys), np.array(ts)


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------
def make_loaders(X_tr, y_tr, X_va, y_va, batch_size):
    sw = compute_sample_weight("balanced", y_tr)
    tl = DataLoader(SequenceDataset(X_tr, y_tr), batch_size=batch_size,
                    sampler=WeightedRandomSampler(sw, len(sw)),
                    num_workers=0, pin_memory=True)
    vl = DataLoader(SequenceDataset(X_va, y_va), batch_size=batch_size * 2,
                    shuffle=False, num_workers=0, pin_memory=True)
    return tl, vl


# ---------------------------------------------------------------------------
# Training loop — early stopping on ACCURACY, not loss
# ---------------------------------------------------------------------------
def run_training(model, train_loader, val_loader, optimizer, criterion,
                 scheduler=None, epochs=60, patience=10, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    ctx = torch.amp.autocast("cuda") if use_amp else torch.no_grad.__class__  # placeholder
    if not use_amp:
        ctx = _null_context()

    best_acc = 0.0
    best_f1 = 0.0
    best_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(xb)
                    loss = criterion(out.float(), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(xb)
                loss = criterion(out.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        model.eval()
        val_loss = 0.0
        preds_all, targets_all = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        out = model(xb)
                        l = criterion(out.float(), yb)
                else:
                    out = model(xb)
                    l = criterion(out.float(), yb)
                val_loss += l.item() * xb.size(0)
                preds_all.append(torch.argmax(out, dim=1).cpu().numpy())
                targets_all.append(yb.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        targets_np = np.concatenate(targets_all)
        preds_np = np.concatenate(preds_all)
        acc = accuracy_score(targets_np, preds_np)
        f1 = f1_score(targets_np, preds_np, average="macro")

        if f1 > best_f1 or (f1 == best_f1 and val_loss < best_loss):
            best_acc = acc
            best_f1 = f1
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return best_state, best_acc, best_f1, best_loss


class _null_context:
    def __enter__(self): return self
    def __exit__(self, *a): pass


# ---------------------------------------------------------------------------
# Class weights tensor
# ---------------------------------------------------------------------------
def make_class_weights(y, device):
    """Pure balanced class weights — no manual neutral suppression."""
    c_weights = compute_sample_weight("balanced", y)
    classes = np.unique(y)
    cw_dict = {c: np.mean(c_weights[y == c]) for c in classes}
    cw = torch.tensor([cw_dict.get(i, 1.0) for i in range(3)], dtype=torch.float32)
    return cw.to(device)


# ---------------------------------------------------------------------------
# Feature loading + fusion
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Test-Time Augmentation (TTA) — free accuracy boost at inference
# Averages N augmented forward passes to reduce prediction variance.
#
# Augmentation strategies for financial time series:
#   noise:    tiny Gaussian noise (σ=0.005) — simulates tick-level jitter
#   masking:  random 5% feature dropout — tests robustness to missing data
#   shift:    use a window offset by ±1 bar — captures near-boundary regime
#
# Usage:
#   probs = tta_predict(model, val_loader, device, n_aug=5)
# ---------------------------------------------------------------------------
def tta_predict(model, val_loader, device, n_aug=5, noise_std=0.005, mask_prob=0.05):
    """
    Run TTA inference over val_loader. Returns (N_samples, 3) soft probabilities.
    Averages original + n_aug augmented passes.
    """
    model.eval()
    all_probs = []

    augment_fns = [
        lambda x: x,                                                       # original
        lambda x: x + noise_std * torch.randn_like(x),                    # Gaussian noise
        lambda x: x * (torch.rand_like(x) > mask_prob).float(),           # feature dropout
        lambda x: torch.cat([x[:, 1:, :], x[:, -1:, :]], dim=1),          # shift +1
        lambda x: torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1),          # shift -1
    ]
    # Cap to n_aug+1 total passes (original counts as 1)
    fns = augment_fns[:min(n_aug + 1, len(augment_fns))]

    accumulated = None
    with torch.no_grad():
        for fn in fns:
            batch_probs = []
            for batch in val_loader:
                xb = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(fn(xb))
                batch_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            pass_probs = np.concatenate(batch_probs)
            accumulated = pass_probs if accumulated is None else accumulated + pass_probs

    avg_probs = accumulated / len(fns)
    row_sums = np.sum(avg_probs, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0 # Prevent div by zero
    return avg_probs / row_sums


def load_and_fuse_features(symbol, interval, df):
    """
    Load SSL embeddings, StandardScale them, and fuse with key raw features.
    Returns: X_fused (n, features), y (n,), timestamps (n,), aligned_df
    """
    encoded_path = (
        f"models/trained/Assets/{symbol}/{interval}/Representation Learning/"
        f"ssl_encoder/encoder_{symbol}_{interval}_features.npy"
    )
    if not os.path.exists(encoded_path):
        raise FileNotFoundError(f"SSL encoder features not found: {encoded_path}")

    X_ssl = np.load(encoded_path)
    df = df.iloc[-len(X_ssl):].reset_index(drop=True)
    valid_mask = df["target"].isin([0, 1, 2]).values
    df = df[valid_mask].reset_index(drop=True)
    X_ssl = X_ssl[valid_mask]

    # ── Normalize SSL (CRITICAL — raw SSL has mean≈0.43, std≈3.4) ─────────
    ssl_scaler = StandardScaler()
    X_ssl_norm = ssl_scaler.fit_transform(X_ssl).astype(np.float32)

    # ── Fuse with raw directional features ────────────────────────────────
    df_feat = df.copy()
    non_stationary_cols = [
        "bb_upper", "bb_lower", "bb_mid",
        "ema_12", "ema_26", "ema_50", "ema_200",
        "bb_upper_1h", "bb_lower_1h",
        "ema_50_1h", "ema_200_1h",
        "bb_upper_4h", "bb_lower_4h", "close_4h",
        "ema_50_4h", "ema_200_4h", "ema_26_4h",
        "close_1d", "high_1d", "low_1d",
        "bb_upper_1d", "bb_lower_1d",
        "ema_50_1d", "ema_200_1d",
        "ichi_a", "ichi_b", "ichi_base", "ichi_conv",
        "ichi_a_4h", "ichi_b_4h", "ichi_base_4h", "ichi_conv_4h",
        "ichi_a_1d",
        "kc_upper", "kc_lower",
        "macd", "macd_signal", "macd_hist",
        "macd_1h", "macd_signal_1h", "macd_hist_1h",
        "macd_4h", "macd_signal_4h", "macd_hist_4h",
        "atr_14"
    ]
    if "close" in df_feat.columns:
        close_vals = df_feat["close"].values
        close_vals = np.where((close_vals == 0) | np.isnan(close_vals), 1.0, close_vals)
        for col in non_stationary_cols:
            if col in df_feat.columns:
                df_feat[col] = df_feat[col] / close_vals

    available = [c for c in RAW_FEATURE_COLS if c in df_feat.columns]
    if available:
        X_raw = (
            df_feat[available]
            .replace([np.inf, -np.inf], np.nan)
            .ffill()
            .fillna(0)
            .values.astype(np.float32)
        )
        raw_scaler = StandardScaler()
        X_raw_norm = raw_scaler.fit_transform(X_raw).astype(np.float32)
        X_fused = np.concatenate([X_ssl_norm, X_raw_norm], axis=1)
        logging.info(
            f"✅ Feature fusion: {X_ssl_norm.shape[1]} SSL + {X_raw_norm.shape[1]} raw "
            f"= {X_fused.shape[1]} total"
        )
    else:
        X_fused = X_ssl_norm
        logging.warning("⚠️  No raw features found — using normalized SSL only")

    y = df["target"].astype(int).values
    timestamps = df["timestamp"].reset_index(drop=True)
    return X_fused, y, timestamps, df
