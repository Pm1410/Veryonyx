import pandas as pd
df = pd.read_parquet("Neuronova/data/processed/BTCUSDT/15m/soft_preds/king_meta_oof.parquet")


for thresh in [0.50, 0.55, 0.60, 0.65]:
    hc_long = df[df["prob_up"] > thresh]
    hc_short = df[df["prob_down"] > thresh]
    hc_neutral = df[df["prob_neutral"] > thresh]
    print(f"thresh={thresh}: Long={len(hc_long)}, Short={len(hc_short)}, Neutral={len(hc_neutral)}")

print(df[["prob_down","prob_neutral","prob_up"]].describe())
print(f"\nMax prob_up ever: {df['prob_up'].max():.4f}")
print(f"Max prob_down ever: {df['prob_down'].max():.4f}")
print(f"Max prob_neutral ever: {df['prob_neutral'].max():.4f}")

# Load king OOF with actual labels
king = pd.read_parquet("Neuronova/data/processed/BTCUSDT/15m/soft_preds/king_meta_oof.parquet")
labeled = pd.read_parquet("Neuronova/data/BTCUSDT/15m/labeled.parquet")

# Merge on timestamp
merged = king.merge(labeled[["timestamp","target"]], on="timestamp", how="inner")

for thresh in [0.50, 0.55, 0.60]:
    long_mask = merged["prob_up"] > thresh
    short_mask = merged["prob_down"] > thresh
    
    if long_mask.sum() > 0:
        long_acc = (merged.loc[long_mask, "target"] == 2).mean()
        print(f"thresh={thresh} | Long acc: {long_acc:.3f} on {long_mask.sum()} trades")
    if short_mask.sum() > 0:
        short_acc = (merged.loc[short_mask, "target"] == 0).mean()
        print(f"thresh={thresh} | Short acc: {short_acc:.3f} on {short_mask.sum()} trades")

merged_sorted = merged.sort_values("timestamp")
recent = merged_sorted.tail(50000)  # last 50k bars
long_mask = recent["prob_up"] > 0.55
print(f"Recent Long acc: {(recent.loc[long_mask,'target']==2).mean():.3f} on {long_mask.sum()} trades")
merged_sorted = merged.sort_values("timestamp")
total = len(merged_sorted)

# Split into quarters and check Long acc at 0.55 threshold
for i in range(4):
    start = int(i * total/4)
    end = int((i+1) * total/4)
    chunk = merged_sorted.iloc[start:end]
    mask = chunk["prob_up"] > 0.55
    if mask.sum() > 10:
        acc = (chunk.loc[mask,"target"]==2).mean()
        ts_start = chunk["timestamp"].iloc[0]
        ts_end = chunk["timestamp"].iloc[-1]
        print(f"Q{i+1} [{ts_start:%Y-%m} to {ts_end:%Y-%m}]: Long acc={acc:.3f} on {mask.sum()} trades")

print(f"Data range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Total bars: {len(df)}")
print(f"King OOF range: {king['timestamp'].min()} to {king['timestamp'].max()}")
print(f"King OOF bars: {len(king)}")
# How many bars in last 6 months
recent_cutoff = pd.Timestamp("2025-10-01")
recent = king[king["timestamp"] > recent_cutoff]
print(f"Bars after Oct 2025: {len(recent)}")
merged_sorted = merged.sort_values("timestamp")
q4 = merged_sorted[merged_sorted["timestamp"] > pd.Timestamp("2025-04-01")]
q4_long = q4[q4["prob_up"] > 0.55]
print(f"Q4 total bars: {len(q4)}")
print(f"Q4 high-conv Long trades: {len(q4_long)}")
print(f"Q4 prob_up stats:\n{q4['prob_up'].describe()}")
# Check if the issue is OOF artifact by looking at 
# how many submodels had coverage in Q4
import os
import pandas as pd

symbols_path = "Neuronova/data/processed/BTCUSDT/15m/soft_preds"
q4_start = pd.Timestamp("2025-04-01")

print("Q4 mean prob_up per submodel:")
for f in sorted(os.listdir(symbols_path)):
    if not f.endswith(".parquet") or "king" in f:
        continue
    df = pd.read_parquet(f"{symbols_path}/{f}")
    if "timestamp" not in df.columns or "prob_up" not in df.columns:
        continue
    q4 = df[df["timestamp"] > q4_start]
    full = df
    print(f"{f.replace('_oof.parquet',''):35} Q4={q4['prob_up'].mean():.3f} std={q4['prob_up'].std():.3f} | Full={full['prob_up'].mean():.3f} std={full['prob_up'].std():.3f}")

import pandas as pd
df = pd.read_parquet("Neuronova/data/BTCUSDT/15m/labeled.parquet")
df["timestamp"] = pd.to_datetime(df["timestamp"])
q4 = df[df["timestamp"] > pd.Timestamp("2025-04-01")]
dist = q4["target"].value_counts(normalize=True).sort_index()
print("Q4 actual label distribution:")
print(dist.rename({0:"Short", 1:"Neutral", 2:"Long"}))

full_dist = df["target"].value_counts(normalize=True).sort_index()
print("\nFull data label distribution:")
print(full_dist.rename({0:"Short", 1:"Neutral", 2:"Long"}))