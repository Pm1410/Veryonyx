import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def load_model(model_path):
    return joblib.load(model_path)

def load_data(data_path, label_col=None):
    df = pd.read_csv(data_path)
    if label_col:
        y = df[label_col]
        X = df.drop(columns=[label_col])
        return X, y
    return df, None

def compute_shap_values(model, X, model_type="tree"):
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
    elif model_type == "mlp" or model_type == "nn":
        explainer = shap.DeepExplainer(model, X[:100])  # limit to 100 for speed
    else:
        explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    return explainer, shap_values

def plot_summary(shap_values, X, save_path=None, max_display=20):
    shap.summary_plot(shap_values, X, max_display=max_display, show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"[✓] SHAP summary plot saved to {save_path}")
    plt.show()

def plot_bar(shap_values, X, save_path=None, max_display=20):
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"[✓] SHAP bar plot saved to {save_path}")
    plt.show()

def explain_single_prediction(shap_values, row_idx, X_row=None, save_path=None):
    """
    Shows a force plot for a single prediction.
    """
    shap.plots.waterfall(shap_values[row_idx], show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"[✓] SHAP force plot saved to {save_path}")
    plt.show()


# === Example Usage ===
if __name__ == "__main__":
    MODEL_PATH = "Neuronova/models/meta/lgbm_model.pkl"
    DATA_PATH = "Neuronova/data/processed/BTCUSDT_15m.csv"
    LABEL_COL = "target"

    model = load_model(MODEL_PATH)
    X, y = load_data(DATA_PATH, label_col=LABEL_COL)

    explainer, shap_values = compute_shap_values(model, X, model_type="tree")

    plot_summary(shap_values, X, save_path="Neuronova/logs/shap_summary.png")
    plot_bar(shap_values, X, save_path="Neuronova/logs/shap_bar.png")
    explain_single_prediction(shap_values, row_idx=0, save_path="Neuronova/logs/shap_row0.png")
