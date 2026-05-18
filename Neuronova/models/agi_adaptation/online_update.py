import os
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

# === Config ===
ROOT = "Neuronova"
FEATURE_PATH = os.path.join(ROOT, "data", "realtime", "latest_features.csv")
MODEL_PATH = os.path.join(ROOT, "models", "meta", "online_model.pkl")
SCALER_PATH = os.path.join(ROOT, "models", "meta", "scaler.pkl")
LOG_PATH = os.path.join(ROOT, "logs", "online_update_log.csv")
TARGET_COL = "target"

# === Load model and scaler ===
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = SGDClassifier(loss="log_loss", learning_rate="optimal", warm_start=True)

if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
else:
    scaler = StandardScaler()

# === Load new data ===
if not os.path.exists(FEATURE_PATH):
    raise FileNotFoundError("Real-time feature file not found!")

df = pd.read_csv(FEATURE_PATH)
if TARGET_COL not in df.columns:
    raise ValueError("Target column not found in real-time data!")

X = df.drop(columns=["timestamp", "symbol", TARGET_COL], errors="ignore")
y = df[TARGET_COL]

# === Scale and update ===
if hasattr(scaler, 'mean_'):
    X_scaled = scaler.transform(X)
else:
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, SCALER_PATH)

model.partial_fit(X_scaled, y, classes=[0, 1, 2])

# === Save updated model ===
joblib.dump(model, MODEL_PATH)

# === Log update ===
log_entry = pd.DataFrame([{
    "timestamp": datetime.utcnow(),
    "samples_used": len(X),
    "target_dist": dict(pd.Series(y).value_counts().to_dict())
}])
header = not os.path.exists(LOG_PATH)
log_entry.to_csv(LOG_PATH, mode='a', index=False, header=header)

print(f"✅ Online model updated with {len(X)} new samples.")
