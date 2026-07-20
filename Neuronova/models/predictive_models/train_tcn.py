"""
TCN (Temporal Convolutional Network) — SSL+Raw feature fusion edition.

Changes vs original:
  - Normalized SSL + raw feature fusion via deep_utils
  - Focal Loss (gamma=2) instead of weighted CrossEntropy
  - 60 epochs / patience 10 final training (was 10/3 → collapsed to neutral)
  - BatchNorm + GELU replaces plain ReLU in conv blocks
  - Early stopping on accuracy (not loss)
  - Warmup + cosine LR schedule
"""

import os, sys, gc, json, warnings, logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
from sklearn.metrics import accuracy_score, classification_report, log_loss, f1_score
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from models.predictive_models.deep_utils import (
    FocalLoss, AsymmetricFocalLoss, SequenceDataset, get_purged_cv_splits, create_sequences,
    make_loaders, run_training, make_class_weights, load_and_fuse_features,
    get_warmup_cosine_scheduler, tta_predict,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ── Architecture ──────────────────────────────────────────────────────────────
class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        p = (kernel_size - 1) * dilation
        self.conv1  = nn.Conv1d(in_ch, out_ch, kernel_size, padding=p, dilation=dilation)
        self.norm1  = nn.BatchNorm1d(out_ch)
        self.act1   = nn.GELU()
        self.drop1  = nn.Dropout(dropout)
        self.conv2  = nn.Conv1d(out_ch, out_ch, kernel_size, padding=p, dilation=dilation)
        self.norm2  = nn.BatchNorm1d(out_ch)
        self.act2   = nn.GELU()
        self.drop2  = nn.Dropout(dropout)
        self.skip   = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.p      = p

    def forward(self, x):
        out = self.conv1(x)
        if self.p: out = out[:, :, :-self.p]
        out = self.drop1(self.act1(self.norm1(out)))
        out = self.conv2(out)
        if self.p: out = out[:, :, :-self.p]
        out = self.drop2(self.act2(self.norm2(out)))
        return nn.functional.gelu(out + self.skip(x))


class TCNClassifier(nn.Module):
    def __init__(self, input_dim, params):
        super().__init__()
        ch = params["units"]
        layers = []
        for i in range(params["layers"]):
            layers.append(CausalConvBlock(
                input_dim if i == 0 else ch, ch,
                params["kernel_size"], 2 ** i, params["dropout"]
            ))
        self.net = nn.Sequential(*layers)
        fc = params.get("fc_units", 128)
        self.head = nn.Sequential(
            nn.Linear(ch, fc), nn.GELU(), nn.Dropout(params["dropout"]),
            nn.Linear(fc, fc // 2), nn.GELU(), nn.Dropout(params["dropout"] * 0.5),
            nn.Linear(fc // 2, 3),
        )

    def forward(self, x):
        # x: (B, T, F) → (B, F, T)
        y = self.net(x.transpose(1, 2))
        return self.head(y.mean(dim=2))  # global avg pool


# ── Main ──────────────────────────────────────────────────────────────────────
def train_tcn_organism(symbol="BTCUSDT", interval="15m", seq_len=96,
                       encoder="ssl", n_trials=6, n_splits=3):
    logging.info(f"\n🚀 TCN (SSL+Raw fusion) for {symbol} {interval}")

    df = pd.read_parquet(f"data/{symbol}/{interval}/labeled_elite.parquet")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    X_all, y_all, timestamps, _ = load_and_fuse_features(symbol, interval, df)
    X_seq, y_seq, ts_seq = create_sequences(X_all, y_all, timestamps, seq_len)
    logging.info(f"Generated {len(X_seq)} sequences × {X_seq.shape[2]} features.")


    input_dim = X_seq.shape[2]
    # Asymmetric Focal Loss: neutral (class 1) gets gamma_pos=0 (pure CE),
    # Long/Short get gamma_neg=4 (hard-example focus). neutral_weight=2.0.
    # No class weight tensor needed — ASL handles per-class focus directly.
    criterion = AsymmetricFocalLoss(gamma_pos=0, gamma_neg=4, neutral_weight=2.0)

    # ── Optuna HPO ───────────────────────────────────────────────────────────
    HPO = 12000
    Xh, yh = (X_seq[-HPO:], y_seq[-HPO:]) if len(X_seq) > HPO else (X_seq, y_seq)

    def objective(trial):
        p = {
            "units":        trial.suggest_categorical("units", [64, 128, 256]),
            "layers":       trial.suggest_int("layers", 3, 7),
            "kernel_size":  trial.suggest_categorical("kernel_size", [3, 5, 7]),
            "dropout":      trial.suggest_float("dropout", 0.1, 0.4),
            "fc_units":     trial.suggest_categorical("fc_units", [64, 128, 256]),
            "lr":           trial.suggest_float("lr", 5e-5, 3e-3, log=True),
            "batch_size":   trial.suggest_categorical("batch_size", [256, 512]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        }
        splits = get_purged_cv_splits(len(Xh), n_splits=1, embargo=32 + seq_len)
        f1_scores = []
        for tr, va in splits:
            sw = compute_sample_weight("balanced", yh[tr])
            tl = torch.utils.data.DataLoader(SequenceDataset(Xh, yh, indices=tr), batch_size=p["batch_size"],
                            sampler=torch.utils.data.WeightedRandomSampler(sw, len(sw)),
                            num_workers=0, pin_memory=True)
            vl = torch.utils.data.DataLoader(SequenceDataset(Xh, yh, indices=va), batch_size=p["batch_size"] * 2,
                            shuffle=False, num_workers=0, pin_memory=True)
            m = TCNClassifier(input_dim, p).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            sched = get_warmup_cosine_scheduler(opt, len(tl), len(tl) * 10)
            st, acc, f1, _ = run_training(m, tl, vl, opt, criterion, sched, epochs=10, patience=4, device=device)
            f1_scores.append(f1)
            del m, tl, vl, opt, sched; torch.cuda.empty_cache(); gc.collect()
        return np.mean(f1_scores)

    logging.info(f"Optuna search ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    bp = study.best_params
    logging.info(f"🏆 Best: {bp}")

    # ── OOF Ensemble ─────────────────────────────────────────────────────────
    splits = get_purged_cv_splits(len(X_seq), n_splits=n_splits, embargo=32 + seq_len)
    models_dir = f"models/trained/Assets/{symbol}/{interval}/Predictive Models/tcn_ensemble"
    os.makedirs(models_dir, exist_ok=True)
    bp.update({"input_dim": input_dim, "seq_len": seq_len})
    with open(f"{models_dir}/tcn_params.json", "w") as f:
        json.dump(bp, f, indent=4)

    oof_probs = np.zeros((len(X_seq), 3))

    for fold, (tr_idx, va_idx) in enumerate(splits):
        logging.info(f"Training Deep Fold {fold+1}/{n_splits}...")
        sw = compute_sample_weight("balanced", y_seq[tr_idx])
        tl = torch.utils.data.DataLoader(SequenceDataset(X_seq, y_seq, indices=tr_idx), batch_size=bp["batch_size"],
                        sampler=torch.utils.data.WeightedRandomSampler(sw, len(sw)),
                        num_workers=0, pin_memory=True)
        vl = torch.utils.data.DataLoader(SequenceDataset(X_seq, y_seq, indices=va_idx), batch_size=bp["batch_size"] * 2,
                        shuffle=False, num_workers=0, pin_memory=True)
        m = TCNClassifier(input_dim, bp).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=bp["lr"], weight_decay=bp["weight_decay"])
        sched = get_warmup_cosine_scheduler(opt, len(tl) * 3, len(tl) * 60)
        st, acc, f1, _ = run_training(m, tl, vl, opt, criterion, sched, epochs=60, patience=10, device=device)
        logging.info(f"  Fold {fold+1} val acc: {acc:.4f}, f1: {f1:.4f}")
        m.load_state_dict(st)
        torch.save(st, f"{models_dir}/tcn_fold_{fold}.pt")

        m.eval()
        oof_probs[va_idx] = tta_predict(m, vl, device, n_aug=4)
        del m, tl, vl, opt, sched; torch.cuda.empty_cache(); gc.collect()

    logging.info(f"✅ Models saved to {models_dir}")

    # ── Eval ─────────────────────────────────────────────────────────────────
    ei = np.concatenate([v for _, v in splits])
    yt, yp_probs = y_seq[ei], oof_probs[ei]
    yp = np.argmax(yp_probs, axis=1)
    logging.info(f"\n--- 💯 TCN OOF ---")
    logging.info(f"Accuracy: {accuracy_score(yt, yp):.4f}  F1: {f1_score(yt, yp, average='macro'):.4f}  LogLoss: {log_loss(yt, yp_probs):.4f}")
    logging.info(f"\n{classification_report(yt, yp, zero_division=0)}")

    df_out = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_out["timestamp"] = ts_seq
    df_out = df_out.iloc[ei].reset_index(drop=True)
    df_out["model"] = f"tcn_{encoder}_ensemble"
    path = f"data/processed/{symbol}/{interval}/soft_preds/tcn_{encoder}_ensemble_oof.parquet"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_out.to_parquet(path, index=False)
    logging.info(f"✅ OOF saved → {path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=[  "ETHUSDT","BNBUSDT","SOLUSDT","AVAXUSDT","DOGEUSDT"])
    p.add_argument("--interval", default="15m")
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--encoder", default="ssl")
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--splits", type=int, default=3)
    args = p.parse_args()
    for sym in args.symbols:
        try:
            train_tcn_organism(sym, args.interval, args.seq_len, args.encoder, args.trials, args.splits)
        except Exception:
            logging.error(f"❌ {sym}:", exc_info=True)
