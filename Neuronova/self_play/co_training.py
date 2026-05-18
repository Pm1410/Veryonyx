import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# === Config ===
ROOT = "Neuronova"
DATA_PATH = os.path.join(ROOT, "data/processed", "full_dataset.csv")  # original features + target
UNLABELED_PATH = os.path.join(ROOT, "data/processed", "unlabeled_features.csv")  # new data without target
MODELS = {
    'model_A': os.path.join(ROOT, 'models', 'classification', 'model_A.pkl'),
    'model_B': os.path.join(ROOT, 'models', 'classification', 'model_B.pkl')
}
OUTPUT_DIR = os.path.join(ROOT, 'competition', 'co_training')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CONF_THRESHOLD = 0.8
MAX_ITER = 5

# === Load Data ===
def load_labeled():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=['symbol', 'timestamp', 'target'])
    y = df['target']
    return X, y


def load_unlabeled():
    return pd.read_csv(UNLABELED_PATH)

# === Pseudo-Labeling Co-Training ===
def co_train():
    # Initial labeled set
    X_lab, y_lab = load_labeled()
    X_unlab = load_unlabeled()

    # Load base models
    model_A = joblib.load(MODELS['model_A'])
    model_B = joblib.load(MODELS['model_B'])

    for iteration in range(1, MAX_ITER + 1):
        print(f"=== Co-Training Iteration {iteration} ===")
        # Predict unlabeled
        probs_A = model_A.predict_proba(X_unlab)
        probs_B = model_B.predict_proba(X_unlab)

        # Select high-confidence indices
        conf_A = np.max(probs_A, axis=1)
        conf_B = np.max(probs_B, axis=1)
        idx_A = np.where(conf_A >= CONF_THRESHOLD)[0]
        idx_B = np.where(conf_B >= CONF_THRESHOLD)[0]

        # Pseudo-labels
        pseudo_B = np.argmax(probs_A[idx_A], axis=1)
        pseudo_A = np.argmax(probs_B[idx_B], axis=1)

        # Augment labeled data
        X_lab = pd.concat([X_lab, X_unlab.iloc[idx_B]], ignore_index=True)
        y_lab = pd.concat([y_lab, pd.Series(pseudo_A)], ignore_index=True)
        X_lab = pd.concat([X_lab, X_unlab.iloc[idx_A]], ignore_index=True)
        y_lab = pd.concat([y_lab, pd.Series(pseudo_B)], ignore_index=True)

        # Remove used unlabeled samples
        used_idx = set(idx_A.tolist() + idx_B.tolist())
        X_unlab = X_unlab.drop(index=list(used_idx)).reset_index(drop=True)

        # Retrain models
        X_train, X_val, y_train, y_val = train_test_split(X_lab, y_lab, test_size=0.2, stratify=y_lab)
        model_A.fit(X_train, y_train)
        model_B.fit(X_train, y_train)

        # Evaluate
        val_pred_A = model_A.predict(X_val)
        val_pred_B = model_B.predict(X_val)
        print(f"Model A Acc: {accuracy_score(y_val, val_pred_A):.4f}")
        print(f"Model B Acc: {accuracy_score(y_val, val_pred_B):.4f}")

    # Save updated models
    joblib.dump(model_A, os.path.join(OUTPUT_DIR, 'model_A_co_trained.pkl'))
    joblib.dump(model_B, os.path.join(OUTPUT_DIR, 'model_B_co_trained.pkl'))
    print("✅ Co-trained models saved to ", OUTPUT_DIR)

if __name__ == '__main__':
    co_train()
