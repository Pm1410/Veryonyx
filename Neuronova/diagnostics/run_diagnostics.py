#!/usr/bin/env python3
"""
Full diagnostic protocol across all symbols.
Writes incremental report sections to reports/diagnostic_report_{SYMBOL}.md
"""

import os
import sys
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import f1_score, recall_score, precision_recall_curve
from sklearn.calibration import calibration_curve

# ─── Config ──────────────────────────────────────────────────────────────────
BASE   = "/home/prateek/Code/personal/Veryonyx/Neuronova"
TF     = "15m"
REPORT_DIR = os.path.join(BASE, "diagnostics", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "DOGEUSDT"]

# ─── Helpers ─────────────────────────────────────────────────────────────────
def write(f, text):
    f.write(text + "\n")
    f.flush()
    print(text)

def flag(condition, msg):
    return f"🚨 **RED FLAG**: {msg}" if condition else f"✅ {msg}"

def load_oof_files(symbol):
    pred_dir = os.path.join(BASE, "data", "processed", symbol, TF, "soft_preds")
    files = {}
    for path in glob.glob(os.path.join(pred_dir, "*.parquet")):
        name = os.path.basename(path).replace(".parquet", "")
        if name == "king_meta_oof":
            continue
        try:
            df = pd.read_parquet(path)
            if all(c in df.columns for c in ["timestamp","prob_down","prob_neutral","prob_up"]):
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                files[name] = df
        except Exception as e:
            print(f"  [WARN] Could not load {name}: {e}")
    return files

def load_king(symbol):
    path = os.path.join(BASE, "data", "processed", symbol, TF, "soft_preds", "king_meta_oof.parquet")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def load_labeled(symbol):
    path = os.path.join(BASE, "data", symbol, TF, "labeled_elite.parquet")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def section(f, title, level=2):
    prefix = "#" * level
    write(f, f"\n{prefix} {title}\n")

# ─── Phase 1: Data Integrity ──────────────────────────────────────────────────
def phase1_data_integrity(f, symbol, labeled):
    section(f, "Phase 1: Data Integrity Tests")
    df = labeled.copy()
    y = df["target"]
    feature_cols = [c for c in df.columns if c not in ["timestamp","target"]]
    X = df[feature_cols].select_dtypes(include=[np.number])

    # 1.1 Leakage Detection
    section(f, "1.1 Leakage Detection", 3)
    try:
        corr = X.corrwith(y.astype(float)).abs().sort_values(ascending=False)
        top20 = corr.head(20)
        write(f, "| Feature | |Correlation with Target| |")
        write(f, "|---|---|")
        for feat, val in top20.items():
            rf = "🚨" if val > 0.3 else "✅"
            write(f, f"| {feat} | {rf} {val:.4f} |")
        max_corr = top20.iloc[0]
        write(f, "")
        write(f, flag(max_corr > 0.3, f"Max feature-target correlation = {max_corr:.4f} (threshold: 0.3)"))
    except Exception as e:
        write(f, f"⚠️ Leakage check failed: {e}")

    # 1.2 Timestamp Continuity
    section(f, "1.2 Timestamp Continuity", 3)
    try:
        df_s = df.sort_values("timestamp")
        gaps = df_s["timestamp"].diff()
        expected = pd.Timedelta("15min")
        large_gaps = gaps[gaps > pd.Timedelta("1h")]
        write(f, f"- Total bars: **{len(df_s):,}**")
        write(f, f"- Date range: **{df_s['timestamp'].min()}** → **{df_s['timestamp'].max()}**")
        write(f, f"- Large gaps (>1h): **{len(large_gaps)}**")
        if len(large_gaps) > 0:
            top_gaps = large_gaps.value_counts().head(5)
            for g, cnt in top_gaps.items():
                write(f, f"  - Gap `{g}` occurred {cnt}x")
        write(f, "")
        write(f, flag(len(large_gaps) > 10, f"Found {len(large_gaps)} gaps >1h (red flag if >4h gaps exist frequently)"))
    except Exception as e:
        write(f, f"⚠️ Timestamp check failed: {e}")

    # 1.3 Label Distribution Stability
    section(f, "1.3 Label Distribution Stability", 3)
    try:
        write(f, "| Window | Short(0) | Neutral(1) | Long(2) | Drift Flag |")
        write(f, "|---|---|---|---|---|")
        window = 5000
        dists = []
        for i in range(0, len(df) - window, window):
            chunk = df.iloc[i:i+window]
            dist = chunk["target"].value_counts(normalize=True)
            s = dist.get(0, 0)
            n = dist.get(1, 0)
            l = dist.get(2, 0)
            dists.append((s, n, l))
            write(f, f"| Bars {i}–{i+window} | {s:.3f} | {n:.3f} | {l:.3f} | — |")
        if len(dists) >= 2:
            drift = max(abs(dists[-1][i] - dists[0][i]) for i in range(3))
            write(f, "")
            write(f, flag(drift > 0.10, f"Max class drift from first to last window = {drift:.3f} (threshold: 0.10)"))
    except Exception as e:
        write(f, f"⚠️ Label distribution check failed: {e}")


# ─── Phase 2: Individual Submodel Diagnostics ────────────────────────────────
def phase2_submodel_diagnostics(f, symbol, oof_files, labeled):
    section(f, "Phase 2: Individual Submodel Diagnostics")
    labels = labeled[["timestamp","target"]].copy()

    # 2.1 Probability Calibration
    section(f, "2.1 Probability Calibration Test", 3)
    write(f, "| Model | ECE (Long) | ECE (Short) | Flag |")
    write(f, "|---|---|---|---|")
    for model_name, df_oof in oof_files.items():
        try:
            merged = df_oof.merge(labels, on="timestamp", how="inner")
            if len(merged) < 100: continue

            ece_vals = []
            for col, lbl in [("prob_up", 2), ("prob_down", 0)]:
                actual = (merged["target"] == lbl).astype(int).values
                probs  = merged[col].clip(1e-6, 1 - 1e-6).values
                fp, mp = calibration_curve(actual, probs, n_bins=10)
                ece = np.mean(np.abs(fp - mp))
                ece_vals.append(ece)

            rf = "🚨" if any(e > 0.05 for e in ece_vals) else "✅"
            write(f, f"| {model_name} | {ece_vals[0]:.4f} | {ece_vals[1]:.4f} | {rf} |")
        except Exception as e:
            write(f, f"| {model_name} | ERROR | {e} | ⚠️ |")

    # 2.2 Temporal Stability
    section(f, "2.2 Temporal Stability Test", 3)
    write(f, "| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |")
    write(f, "|---|---|---|---|---|---|---|---|")
    for model_name, df_oof in oof_files.items():
        try:
            merged = df_oof.merge(labels, on="timestamp", how="inner").sort_values("timestamp")
            if len(merged) < 200: continue
            n = len(merged)
            q = n // 4
            accs, f1s = [], []
            for qi in range(4):
                chunk = merged.iloc[qi*q:(qi+1)*q]
                preds = chunk[["prob_down","prob_neutral","prob_up"]].values.argmax(axis=1)
                accs.append((preds == chunk["target"].values).mean())
                f1s.append(f1_score(chunk["target"], preds, average="macro", zero_division=0))
            drop = accs[0] - accs[3]
            rf = "🚨" if drop > 0.05 else "✅"
            write(f, f"| {model_name} | {accs[0]:.3f} | {accs[1]:.3f} | {accs[2]:.3f} | {accs[3]:.3f} | {f1s[0]:.3f} | {f1s[3]:.3f} | {rf} |")
        except Exception as e:
            write(f, f"| {model_name} | ERROR | — | — | — | — | — | ⚠️ |")

    # 2.3 Neutral Collapse
    section(f, "2.3 Neutral Collapse Detection", 3)
    write(f, "| Model | Neutral Pred% | Neutral Recall | Flag |")
    write(f, "|---|---|---|---|")
    for model_name, df_oof in oof_files.items():
        try:
            merged = df_oof.merge(labels, on="timestamp", how="inner")
            if len(merged) < 100: continue
            preds = merged[["prob_down","prob_neutral","prob_up"]].values.argmax(axis=1)
            neutral_pct = (preds == 1).mean() * 100
            classes_present = np.unique(merged["target"].values)
            if 1 in classes_present:
                nr = recall_score(merged["target"], preds, labels=[1], average=None, zero_division=0)[0]
            else:
                nr = 0.0
            rf = "🚨" if neutral_pct < 5 or nr < 0.15 else "✅"
            write(f, f"| {model_name} | {neutral_pct:.1f}% | {nr:.3f} | {rf} |")
        except Exception as e:
            write(f, f"| {model_name} | ERROR | {e} | ⚠️ |")

    # 2.4 Probability Variance
    section(f, "2.4 Probability Variance Test", 3)
    write(f, "| Model | std_up | std_down | avg_max_conf | Flag |")
    write(f, "|---|---|---|---|---|")
    for model_name, df_oof in oof_files.items():
        try:
            std_up   = df_oof["prob_up"].std()
            std_down = df_oof["prob_down"].std()
            avg_max  = df_oof[["prob_down","prob_neutral","prob_up"]].max(axis=1).mean()
            rf = "🚨" if std_up < 0.05 or avg_max < 0.45 else "✅"
            write(f, f"| {model_name} | {std_up:.4f} | {std_down:.4f} | {avg_max:.4f} | {rf} |")
        except Exception as e:
            write(f, f"| {model_name} | ERROR | — | — | ⚠️ |")


# ─── Phase 3: Ensemble Diversity ──────────────────────────────────────────────
def phase3_ensemble_diversity(f, symbol, oof_files, labeled):
    section(f, "Phase 3: Ensemble Diversity Tests")
    labels = labeled[["timestamp","target"]].copy()

    # 3.1 Pairwise Error Correlation
    section(f, "3.1 Pairwise Error Correlation", 3)
    error_matrix = {}
    model_names = list(oof_files.keys())
    for model_name, df_oof in oof_files.items():
        try:
            merged = df_oof.merge(labels, on="timestamp", how="inner").sort_values("timestamp")
            preds = merged[["prob_down","prob_neutral","prob_up"]].values.argmax(axis=1)
            error_matrix[model_name] = pd.Series(
                (preds != merged["target"].values).astype(int),
                index=merged["timestamp"].values
            )
        except:
            pass
    if len(error_matrix) >= 2:
        err_df = pd.DataFrame(error_matrix)
        corr_mat = err_df.corr().round(3)
        write(f, "Error correlation matrix (flag if >0.7):\n")
        write(f, "| Model | " + " | ".join(corr_mat.columns) + " |")
        write(f, "|---|" + "---|" * len(corr_mat.columns))
        for idx, row in corr_mat.iterrows():
            vals = []
            for col, v in row.items():
                if col == idx:
                    vals.append("—")
                elif v > 0.7:
                    vals.append(f"🚨{v}")
                else:
                    vals.append(str(v))
            write(f, f"| {idx} | " + " | ".join(vals) + " |")
    else:
        write(f, "⚠️ Not enough models for correlation matrix.")

    # 3.2 Unique Correct Predictions
    section(f, "3.2 Unique Correct Prediction Test", 3)
    write(f, "| Model | Unique Correct Preds | Flag |")
    write(f, "|---|---|---|")
    pred_dict = {}
    for model_name, df_oof in oof_files.items():
        try:
            merged = df_oof.merge(labels, on="timestamp", how="inner")
            preds = merged[["prob_down","prob_neutral","prob_up"]].values.argmax(axis=1)
            pred_dict[model_name] = {
                "merged": merged,
                "preds": preds,
                "correct": (preds == merged["target"].values)
            }
        except:
            pass
    for model_name in pred_dict:
        try:
            others_wrong = np.ones(len(pred_dict[model_name]["merged"]), dtype=bool)
            ts_self = pred_dict[model_name]["merged"]["timestamp"].values
            for other in pred_dict:
                if other == model_name: continue
                other_ts   = pred_dict[other]["merged"]["timestamp"].values
                other_corr = pred_dict[other]["correct"]
                # align by timestamp intersection
                self_mask  = np.isin(ts_self, other_ts)
                other_mask = np.isin(other_ts, ts_self)
                if self_mask.sum() == 0: continue
                # rebuild others_wrong over common timestamps
                tmp = np.ones(self_mask.sum(), dtype=bool)
                oc_aligned = other_corr[other_mask]
                min_len = min(len(tmp), len(oc_aligned))
                tmp[:min_len] &= ~oc_aligned[:min_len]
                others_wrong[self_mask] &= tmp
            unique_correct = (pred_dict[model_name]["correct"] & others_wrong).sum()
            rf = "⚠️" if unique_correct < 10 else "✅"
            write(f, f"| {model_name} | {unique_correct} | {rf} |")
        except Exception as e:
            write(f, f"| {model_name} | ERROR: {e} | ⚠️ |")


# ─── Phase 4: King Meta Diagnostics ───────────────────────────────────────────
def phase4_king_diagnostics(f, symbol, king, labeled):
    section(f, "Phase 4: King Meta Diagnostics")
    labels = labeled[["timestamp","target"]].copy()
    king_merged = king.merge(labels, on="timestamp", how="inner").sort_values("timestamp")

    if len(king_merged) < 50:
        write(f, "⚠️ Not enough King OOF data to run diagnostics.")
        return

    # 4.1 King Confidence Distribution
    section(f, "4.1 King Confidence Distribution", 3)
    max_conf = king_merged[["prob_down","prob_neutral","prob_up"]].max(axis=1)
    write(f, "| Threshold | % of Bars | # Bars |")
    write(f, "|---|---|---|")
    for thresh in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        pct = (max_conf > thresh).mean() * 100
        n   = int(pct / 100 * len(king_merged))
        write(f, f"| >{thresh} | {pct:.1f}% | {n} |")
    low_commit = (max_conf > 0.55).mean() * 100
    write(f, "")
    write(f, flag(low_commit < 2.0, f"{low_commit:.1f}% of bars above 0.55 confidence (threshold: 2%)"))

    # 4.2 King Precision-Recall Curve
    section(f, "4.2 King Precision-Recall Curve", 3)
    for direction, col, lbl_val in [("Long", "prob_up", 2), ("Short", "prob_down", 0)]:
        actual = (king_merged["target"] == lbl_val).astype(int)
        if actual.sum() < 10:
            write(f, f"⚠️ Not enough {direction} labels.")
            continue
        prec, rec, thresholds = precision_recall_curve(actual, king_merged[col])
        write(f, f"\n**{direction} Precision-Recall:**")
        write(f, "| Threshold | Precision | Recall | Estimated Trades |")
        write(f, "|---|---|---|---|")
        step = max(1, len(thresholds) // 15)
        for t, p, r in zip(thresholds[::step], prec[::step], rec[::step]):
            est = int(r * actual.sum())
            marker = "⭐" if p >= 0.55 else ""
            write(f, f"| {t:.3f} | {p:.3f} | {r:.3f} | {est} {marker}|")

    # 4.3 Kelly Criterion
    section(f, "4.3 Kelly Criterion Edge Test", 3)
    write(f, "| Threshold | Win Rate | Kelly Fraction | Trades | Flag |")
    write(f, "|---|---|---|---|---|")
    for thresh in [0.50, 0.52, 0.55, 0.58, 0.60]:
        mask = king_merged["prob_up"] > thresh
        if mask.sum() < 50: continue
        wr     = (king_merged.loc[mask, "target"] == 2).mean()
        kelly  = wr - (1 - wr)
        rf     = "🚨" if kelly < 0 else "✅"
        write(f, f"| {thresh} | {wr:.3f} | {kelly:.3f} | {mask.sum()} | {rf} |")

    # 4.4 Drawdown Simulation
    section(f, "4.4 Drawdown Simulation (Long, thresh=0.55)", 3)
    try:
        long_signals = king_merged[king_merged["prob_up"] > 0.55].copy()
        if len(long_signals) < 10:
            write(f, "⚠️ Fewer than 10 long signals at 0.55 threshold.")
        else:
            long_signals["correct"] = (long_signals["target"] == 2).astype(int)
            long_signals["pnl"]     = long_signals["correct"].map({1: 1.0, 0: -1.0})
            equity   = long_signals["pnl"].cumsum()
            peak     = equity.cummax()
            drawdown = equity - peak
            max_dd   = drawdown.min()
            sharpe   = long_signals["pnl"].mean() / (long_signals["pnl"].std() + 1e-9)
            write(f, f"- Total trades: **{len(long_signals)}**")
            write(f, f"- Win rate: **{long_signals['correct'].mean():.3f}**")
            write(f, f"- Total PnL (units): **{equity.iloc[-1]:.1f}**")
            write(f, f"- Max Drawdown (units): **{max_dd:.1f}**")
            write(f, f"- Sharpe proxy: **{sharpe:.3f}**")
            write(f, "")
            write(f, flag(max_dd < -20, f"Max drawdown = {max_dd:.1f} units (threshold: -20)"))
            write(f, flag(sharpe < 0.05, f"Sharpe proxy = {sharpe:.3f} (threshold: 0.05)"))
    except Exception as e:
        write(f, f"⚠️ Drawdown simulation failed: {e}")


# ─── Phase 5: Regime Robustness ───────────────────────────────────────────────
def phase5_regime_robustness(f, symbol, king, labeled):
    section(f, "Phase 5: Regime Robustness Tests")
    labels = labeled[["timestamp","target"]].copy()
    df = labeled.copy()

    # 5.1 Bull/Bear/Sideways
    section(f, "5.1 Bull/Bear/Sideways Performance", 3)
    try:
        df["ema200"] = df["close"].ewm(span=200).mean()
        df["regime"] = np.where(df["close"] > df["ema200"] * 1.02, "bull",
                       np.where(df["close"] < df["ema200"] * 0.98, "bear", "sideways"))
        king_reg = king.merge(df[["timestamp","regime"]], on="timestamp", how="inner")
        king_reg = king_reg.merge(labels, on="timestamp", how="inner")
        write(f, "| Regime | Long Acc | Trades | Total Bars | Flag |")
        write(f, "|---|---|---|---|---|")
        for regime in ["bull", "bear", "sideways"]:
            chunk = king_reg[king_reg["regime"] == regime]
            long_s = chunk[chunk["prob_up"] > 0.55]
            if len(long_s) < 20:
                write(f, f"| {regime} | — | {len(long_s)} | {len(chunk)} | ⚠️ too few |")
                continue
            acc = (long_s["target"] == 2).mean()
            rf = "🚨" if acc < 0.45 else "✅"
            write(f, f"| {regime} | {acc:.3f} | {len(long_s)} | {len(chunk)} | {rf} |")
    except Exception as e:
        write(f, f"⚠️ Regime test failed: {e}")

    # 5.2 Volatility Regime
    section(f, "5.2 Volatility Regime Performance", 3)
    try:
        df["atr_pct"] = df["atr_14"] / df["close"]
        df["vol_regime"] = pd.qcut(df["atr_pct"], q=3, labels=["low_vol","mid_vol","high_vol"], duplicates="drop")
        king_vol = king.merge(df[["timestamp","vol_regime"]], on="timestamp", how="inner")
        king_vol = king_vol.merge(labels, on="timestamp", how="inner")
        write(f, "| Vol Regime | Long Acc | Trades | Flag |")
        write(f, "|---|---|---|---|")
        for vol in ["low_vol","mid_vol","high_vol"]:
            chunk = king_vol[king_vol["vol_regime"] == vol]
            long_s = chunk[chunk["prob_up"] > 0.55]
            if len(long_s) < 20:
                write(f, f"| {vol} | — | {len(long_s)} | ⚠️ too few |")
                continue
            acc = (long_s["target"] == 2).mean()
            rf = "🚨" if acc < 0.45 else "✅"
            write(f, f"| {vol} | {acc:.3f} | {len(long_s)} | {rf} |")
    except Exception as e:
        write(f, f"⚠️ Volatility regime test failed: {e}")


# ─── Summary Scorecard ────────────────────────────────────────────────────────
def write_summary_header(f, symbol):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write(f, f"# Diagnostic Report — {symbol}")
    write(f, f"\n> **Generated:** {now}  ")
    write(f, f"> **Timeframe:** {TF}  ")
    write(f, f"> **Protocol:** Full 5-Phase R&D Diagnostic\n")
    write(f, "---\n")


# ─── Main ─────────────────────────────────────────────────────────────────────
def run_symbol(symbol):
    report_path = os.path.join(REPORT_DIR, f"diagnostic_{symbol}.md")
    print(f"\n{'='*60}")
    print(f"  RUNNING DIAGNOSTICS: {symbol}")
    print(f"  Report: {report_path}")
    print(f"{'='*60}\n")

    # Load data
    try:
        labeled = load_labeled(symbol)
    except Exception as e:
        print(f"[ERROR] Cannot load labeled data for {symbol}: {e}")
        return

    oof_files = load_oof_files(symbol)
    if not oof_files:
        print(f"[WARN] No OOF files found for {symbol}, skipping submodel phases.")

    try:
        king = load_king(symbol)
        has_king = True
    except Exception as e:
        print(f"[WARN] No king OOF for {symbol}: {e}")
        king = None
        has_king = False

    with open(report_path, "w") as f:
        write_summary_header(f, symbol)

        # Phase 1
        phase1_data_integrity(f, symbol, labeled)

        # Phase 2
        if oof_files:
            phase2_submodel_diagnostics(f, symbol, oof_files, labeled)
        else:
            write(f, "\n## Phase 2: Skipped — No OOF files found\n")

        # Phase 3
        if len(oof_files) >= 2:
            phase3_ensemble_diversity(f, symbol, oof_files, labeled)
        else:
            write(f, "\n## Phase 3: Skipped — Need ≥2 OOF files\n")

        # Phase 4
        if has_king:
            phase4_king_diagnostics(f, symbol, king, labeled)
        else:
            write(f, "\n## Phase 4: Skipped — No king_meta_oof found\n")

        # Phase 5
        if has_king:
            phase5_regime_robustness(f, symbol, king, labeled)
        else:
            write(f, "\n## Phase 5: Skipped — No king_meta_oof found\n")

        write(f, "\n---\n")
        write(f, f"_End of diagnostic report for {symbol}. Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n")

    print(f"\n✅ Report written: {report_path}\n")


if __name__ == "__main__":
    target_symbols = sys.argv[1:] if len(sys.argv) > 1 else SYMBOLS
    for sym in target_symbols:
        run_symbol(sym)

    print("\n" + "="*60)
    print("  ALL DIAGNOSTICS COMPLETE")
    print(f"  Reports in: {REPORT_DIR}")
    print("="*60)
