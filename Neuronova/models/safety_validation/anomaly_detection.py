import os
import pandas as pd
import numpy as np
from datetime import datetime

# === Config ===
ROOT = "Neuronova"
FEATURE_HISTORY_PATH = os.path.join(ROOT, "data/processed")  # folder containing feature CSVs
LOG_PATH = os.path.join(ROOT, "logs", "anomaly_log.csv")
WINDOW = 1000           # Number of past samples to compute baseline
Z_THRESHOLD = 3.0       # Z-score threshold for anomaly

# === Utility Functions ===
def compute_baseline_stats(df: pd.DataFrame):
    """
    Compute mean and std for each feature column over baseline window.
    """
    stats = {}
    for col in df.columns:
        stats[col] = {'mean': df[col].mean(), 'std': df[col].std()}
    return stats


def detect_anomalies(latest: pd.Series, stats: dict, threshold: float):
    """
    Given a new sample and baseline stats, return list of (feature, z_score) anomalies.
    """
    anomalies = []
    for col, val in latest.items():
        if col not in stats or stats[col]['std'] == 0:
            continue
        z = (val - stats[col]['mean']) / stats[col]['std']
        if abs(z) > threshold:
            anomalies.append((col, round(z, 2)))
    return anomalies

# === Main Execution ===
def main():
    # Collect all feature files
    files = [f for f in os.listdir(FEATURE_HISTORY_PATH) if f.endswith("_features.csv")]
    if not files:
        print("⚠️ No feature files found.")
        return

    # Load and concatenate last WINDOW rows from each symbol's features
    df_list = []
    for file in files:
        df = pd.read_csv(os.path.join(FEATURE_HISTORY_PATH, file))
        if len(df) >= WINDOW:
            df_list.append(df.tail(WINDOW).drop(columns=[c for c in ['timestamp','symbol'] if c in df.columns]))
    if not df_list:
        print("⚠️ Not enough history for baseline computation.")
        return
    history_df = pd.concat(df_list, ignore_index=True)

    # Compute baseline stats
    stats = compute_baseline_stats(history_df)

    # Load latest sample (most recent row across all symbols)
    latest_records = []
    for file in files:
        df = pd.read_csv(os.path.join(FEATURE_HISTORY_PATH, file))
        last = df.iloc[-1].drop(labels=[c for c in ['timestamp','symbol'] if c in df.columns])
        latest_records.append((file.replace('_features.csv',''), last))

    # Check each symbol for anomalies
    log_entries = []
    for symbol, sample in latest_records:
        anomalies = detect_anomalies(sample, stats, Z_THRESHOLD)
        if anomalies:
            for feature, z in anomalies:
                log_entries.append({
                    'timestamp': datetime.utcnow(),
                    'symbol': symbol,
                    'feature': feature,
                    'z_score': z
                })

    # Append to anomaly log
    if log_entries:
        df_log = pd.DataFrame(log_entries)
        header = not os.path.exists(LOG_PATH)
        df_log.to_csv(LOG_PATH, mode='a', index=False, header=header)
        print(f"🚨 Detected {len(log_entries)} anomalies, logged to {LOG_PATH}")
    else:
        print(f"{datetime.utcnow()} - No anomalies detected.")

if __name__ == '__main__':
    main()
