import os
import pandas as pd
import subprocess
from datetime import datetime, timedelta

# === Config ===
ROOT = "Neuronova"
ANOMALY_LOG = os.path.join(ROOT, "logs", "anomaly_log.csv")
LAST_RETRAIN_LOG = os.path.join(ROOT, "logs", "retrain_log.csv")
DRIFT_WINDOW_HOURS = 24           # look back window for anomalies
ANOMALY_THRESHOLD = 10           # number of anomalies to trigger retrain

# Training scripts to call
TRAIN_SCRIPTS = [
    os.path.join(ROOT, "models", "train_meta_model.py"),
    os.path.join(ROOT, "models", "train_lstm.py"),
    os.path.join(ROOT, "models", "train_transformer.py"),
]

# === Functions ===
def load_recent_anomalies():
    if not os.path.exists(ANOMALY_LOG):
        return pd.DataFrame()
    df = pd.read_csv(ANOMALY_LOG, parse_dates=["timestamp"] )
    cutoff = datetime.utcnow() - timedelta(hours=DRIFT_WINDOW_HOURS)
    return df[df['timestamp'] >= cutoff]


def should_retrain(anomalies_df):
    return len(anomalies_df) >= ANOMALY_THRESHOLD


def record_retrain_event():
    os.makedirs(os.path.dirname(LAST_RETRAIN_LOG), exist_ok=True)
    entry = {
        'timestamp': datetime.utcnow(),
        'reason': 'anomaly_drift',
        'anomaly_count': len(load_recent_anomalies())
    }
    df = pd.DataFrame([entry])
    if os.path.exists(LAST_RETRAIN_LOG):
        df.to_csv(LAST_RETRAIN_LOG, mode='a', index=False, header=False)
    else:
        df.to_csv(LAST_RETRAIN_LOG, index=False)
    print(f"🛠️ Retrain event logged: {entry}")


def run_retrain():
    print("🛠️ Starting auto-retraining due to detected drift...")
    for script in TRAIN_SCRIPTS:
        if os.path.exists(script):
            print(f"🔄 Executing {script}...")
            subprocess.run(["python", script], cwd=ROOT)
        else:
            print(f"⚠️ Script not found: {script}")
    record_retrain_event()
    print("✅ Auto-retraining complete.")

# === Main ===
if __name__ == '__main__':
    anomalies = load_recent_anomalies()
    if should_retrain(anomalies):
        run_retrain()
    else:
        print(f"{datetime.utcnow()} - Anomaly count {len(anomalies)} below threshold; no retrain.")
