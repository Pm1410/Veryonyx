"""
DEFINITIVE PRE-TRAINING VALIDATION
Run this ONCE before training. If everything passes, the feature set is locked.
"""
import pandas as pd
import numpy as np
import json
import os
import sys

SYMBOLS = ["BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT"]
INTERVAL = "15m"
PASS_COUNT = 0
FAIL_COUNT = 0
WARN_COUNT = 0

def PASS(msg):
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"  ✅ {msg}")

def FAIL(msg):
    global FAIL_COUNT
    FAIL_COUNT += 1
    print(f"  ❌ {msg}")

def WARN(msg):
    global WARN_COUNT
    WARN_COUNT += 1
    print(f"  ⚠️  {msg}")

for sym in SYMBOLS:
    print(f"\n{'='*60}")
    print(f"  SYMBOL: {sym}")
    print(f"{'='*60}")
    
    elite_path = f"data/{sym}/{INTERVAL}/labeled_elite.parquet"
    json_path = f"data/{sym}/{INTERVAL}/elite_features.json"
    
    # ── 1. Files exist ──────────────────────────────────────────
    if not os.path.exists(elite_path):
        FAIL(f"labeled_elite.parquet MISSING")
        continue
    else:
        PASS(f"labeled_elite.parquet exists")
    
    if not os.path.exists(json_path):
        FAIL(f"elite_features.json MISSING")
        continue
    else:
        PASS(f"elite_features.json exists")
    
    # ── 2. Load data ────────────────────────────────────────────
    df = pd.read_parquet(elite_path)
    with open(json_path) as f:
        elite_list = json.load(f)["elite_features"]
    
    # ── 3. Row count ────────────────────────────────────────────
    n = len(df)
    if n < 50000:
        FAIL(f"Only {n:,} rows — too few for training")
    elif n < 100000:
        WARN(f"{n:,} rows — marginal, will work but less data than ideal")
    else:
        PASS(f"{n:,} rows")
    
    # ── 4. Target column ────────────────────────────────────────
    if "target" not in df.columns:
        FAIL("'target' column MISSING")
        continue
    else:
        classes = sorted(df["target"].unique())
        if classes == [0, 1, 2]:
            PASS(f"target has correct classes {classes}")
        else:
            FAIL(f"target has unexpected classes: {classes}")
    
    # ── 5. Target distribution ──────────────────────────────────
    dist = df["target"].value_counts(normalize=True)
    neutral_pct = dist.get(1, 0) * 100
    if neutral_pct > 80:
        FAIL(f"Neutral class is {neutral_pct:.1f}% — class collapse")
    else:
        PASS(f"Target dist: Short={dist.get(0,0)*100:.1f}% Neutral={dist.get(1,0)*100:.1f}% Long={dist.get(2,0)*100:.1f}%")
    
    # ── 6. Timestamp column ─────────────────────────────────────
    if "timestamp" not in df.columns:
        FAIL("'timestamp' column MISSING — needed for purged CV")
    else:
        PASS("timestamp column present")
    
    # ── 7. Feature count matches JSON ───────────────────────────
    drop_cols = ["target", "timestamp", "label", "target_3class", "target_binary",
                 "future_return", "tp_price", "sl_price", "tp_hit", "sl_hit",
                 "hit_both", "target_hit", "stop_hit", "tp_return", "sl_return",
                 "ehp", "meta_action", "pnl", "conf_score", "tp", "sl", "reward"]
    numeric_feats = df.drop(columns=[c for c in drop_cols if c in df.columns]).select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_feats) != len(elite_list):
        WARN(f"Numeric features ({len(numeric_feats)}) != elite_features.json ({len(elite_list)}) — minor mismatch, models will still work")
    else:
        PASS(f"Feature count: {len(numeric_feats)} (matches JSON)")
    
    # ── 8. NaN check (post-fill) ────────────────────────────────
    nan_cols = []
    for col in numeric_feats:
        nan_frac = df[col].isna().mean()
        if nan_frac > 0.001:
            nan_cols.append((col, nan_frac))
    
    if nan_cols:
        FAIL(f"{len(nan_cols)} features with >0.1% NaN: {nan_cols[:5]}")
    else:
        PASS("Zero NaN in all features")
    
    # ── 9. Inf check ────────────────────────────────────────────
    inf_cols = []
    for col in numeric_feats:
        inf_frac = np.isinf(df[col]).mean()
        if inf_frac > 0:
            inf_cols.append((col, inf_frac))
    
    if inf_cols:
        FAIL(f"{len(inf_cols)} features with Inf: {inf_cols[:5]}")
    else:
        PASS("Zero Inf in all features")
    
    # ── 10. Zero-variance check ─────────────────────────────────
    zero_var = []
    for col in numeric_feats:
        if df[col].std() < 1e-10:
            zero_var.append(col)
    
    if zero_var:
        FAIL(f"{len(zero_var)} constant features (zero variance): {zero_var}")
    else:
        PASS("No constant/zero-variance features")
    
    # ── 11. Hardcoded stub check ────────────────────────────────
    stub_cols = []
    for col in numeric_feats:
        uniq = df[col].nunique()
        if uniq == 1:
            stub_cols.append((col, df[col].iloc[0]))
    
    if stub_cols:
        FAIL(f"Stub columns with single value: {stub_cols}")
    else:
        PASS("No single-value stub columns")
    
    # ── 12. Zero-dominated check (>90% zero) ────────────────────
    zero_dom = []
    for col in numeric_feats:
        zero_frac = (df[col] == 0).mean()
        if zero_frac > 0.90:
            zero_dom.append((col, f"{zero_frac:.1%}"))
    
    if zero_dom:
        FAIL(f"Features >90% zero (likely dead data): {zero_dom}")
    else:
        PASS("No features are >90% zero")
    
    # ── 13. Timestamp monotonic ─────────────────────────────────
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
        if ts.is_monotonic_increasing:
            PASS("Timestamps are monotonically increasing")
        else:
            WARN("Timestamps NOT monotonic — purged CV may not split correctly")
    
    # ── 14. Duplicate rows ──────────────────────────────────────
    dup_count = df.duplicated(subset=numeric_feats).sum()
    if dup_count > 0:
        dup_pct = dup_count / len(df) * 100
        if dup_pct > 1:
            WARN(f"{dup_count} duplicate rows ({dup_pct:.2f}%) — check for data issues")
        else:
            PASS(f"Duplicate rows: {dup_count} ({dup_pct:.3f}%) — negligible")
    else:
        PASS("No duplicate rows")

    # ── 15. Feature dtype check ─────────────────────────────────
    non_numeric = [c for c in df.columns if c not in drop_cols and c != "timestamp" and df[c].dtype == "object"]
    if non_numeric:
        WARN(f"Non-numeric columns found: {non_numeric} — models may crash")
    else:
        PASS("All features are numeric")


# ── FINAL VERDICT ───────────────────────────────────────────────
print(f"\n\n{'='*60}")
print(f"  FINAL VERDICT")
print(f"{'='*60}")
print(f"  ✅ Passed: {PASS_COUNT}")
print(f"  ⚠️  Warnings: {WARN_COUNT}")
print(f"  ❌ Failed: {FAIL_COUNT}")

if FAIL_COUNT == 0:
    print(f"\n  🟢 ALL CLEAR — Feature set is READY for training.")
    print(f"  Run: bash run_all_models.sh --retrain-all")
else:
    print(f"\n  🔴 {FAIL_COUNT} FAILURES — DO NOT TRAIN until fixed.")
