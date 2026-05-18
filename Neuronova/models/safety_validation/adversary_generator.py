import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# === Config ===
ROOT = "Neuronova"
DATA_PATH = os.path.join(ROOT, "data", "processed", "full_dataset.csv")
SAVE_PATH = os.path.join(ROOT, "adversarial_framework", "adversarial_samples.csv")
TARGET_COLUMN = "target"
INTENSITY = 0.05  # % perturbation of normalized features
SEED = 42
np.random.seed(SEED)

# === Load and Normalize ===
df = pd.read_csv(DATA_PATH)
features = df.drop(columns=["timestamp", "symbol", TARGET_COLUMN], errors="ignore")
target = df[TARGET_COLUMN].values

scaler = MinMaxScaler()
X_norm = scaler.fit_transform(features)

# === Perturb Features to Confuse Model ===
def generate_adversarial(X, epsilon=INTENSITY):
    noise = epsilon * np.sign(np.random.randn(*X.shape))
    return np.clip(X + noise, 0, 1)

X_adv = generate_adversarial(X_norm)
features_adv = pd.DataFrame(scaler.inverse_transform(X_adv), columns=features.columns)

# === Assemble Adversarial Dataset ===
adversarial_df = df.copy()
adversarial_df.update(features_adv)
adversarial_df["is_adversarial"] = 1

# === Save Output ===
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
adversarial_df.to_csv(SAVE_PATH, index=False)
print(f"⚠️ Adversarial samples saved to {SAVE_PATH}")
