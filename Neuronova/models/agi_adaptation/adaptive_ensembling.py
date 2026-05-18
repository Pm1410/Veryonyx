import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

# === Config ===
ROOT = "Neuronova"
SOFT_PREDS_DIR = os.path.join(ROOT, "data", "soft_preds")
LABEL_PATH = os.path.join(ROOT, "data", "processed", "full_dataset.csv")
SAVE_PATH = os.path.join(ROOT, "models", "meta", "adaptive_ensemble.pkl")

# === Load All Model Soft Predictions ===
def load_soft_predictions():
    soft_preds = []
    for file in os.listdir(SOFT_PREDS_DIR):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(SOFT_PREDS_DIR, file))
            soft_preds.append(df.drop(columns=["timestamp", "symbol"], errors="ignore"))
    return pd.concat(soft_preds, axis=1)

# === Load True Labels ===
def load_labels():
    df = pd.read_csv(LABEL_PATH)
    return df["target"]

# === Fit Adaptive Weighting Ensemble ===
def train_meta_ensemble(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    meta_model = LogisticRegression(max_iter=500, multi_class='multinomial')
    meta_model.fit(X_scaled, y)
    return meta_model, scaler

# === Main Execution ===
if __name__ == "__main__":
    print("🔄 Loading soft predictions from base models...")
    X_soft = load_soft_predictions()
    y_true = load_labels()

    print("🤖 Training adaptive ensemble meta-model...")
    model, scaler = train_meta_ensemble(X_soft, y_true)

    print("💾 Saving ensemble model...")
    joblib.dump({"model": model, "scaler": scaler}, SAVE_PATH)
    print(f"✅ Adaptive ensemble saved to {SAVE_PATH}")