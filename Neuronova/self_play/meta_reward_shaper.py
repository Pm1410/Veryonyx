import os
import pandas as pd
import numpy as np
import argparse
import yaml
from datetime import datetime

# === Load Reward Config ===
def load_config(config_path="Neuronova/config/reward_config.yaml", symbol="default"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config.get(symbol, config["default"])

# === Offline Reward Shaping ===
def shape_rewards(pred_file, label_file, out_file=None, config=None):
    """
    Reward = alpha * confidence^gamma - beta * EHP * wrong_penalty
           + TP/SL + whale bonus
    """
    pred_df = pd.read_csv(pred_file, parse_dates=["timestamp"]).set_index("timestamp")
    label_df = pd.read_csv(label_file, parse_dates=["timestamp"]).set_index("timestamp")

    df = pred_df.join(label_df[["label", "ehp", "sl_tp_label", "whale_activity"]], how="inner").dropna()

    # === Config params ===
    alpha = config.get("alpha", 1.0)
    beta = config.get("beta", 0.01)
    gamma = config.get("gamma", 1.0)
    tp_bonus = config.get("tp_bonus", 1.0)
    sl_penalty = config.get("sl_penalty", -1.0)
    whale_bonus = config.get("whale_bonus", 0.5)

    # === Base Reward ===
    prob_cols = ["prob_down", "prob_neutral", "prob_up"]
    prob_matrix = df[prob_cols].values
    true_labels = df["label"].astype(int).values
    pred_classes = np.argmax(prob_matrix, axis=1)
    confidence = prob_matrix[np.arange(len(df)), true_labels]
    wrong_penalty = (pred_classes != true_labels).astype(float)
    ehp_penalty = beta * df["ehp"].values * wrong_penalty

    conf_reward = alpha * (confidence ** gamma)
    base_reward = conf_reward - ehp_penalty

    # === Additional Shaping ===
    tp_bonus_arr = (df["sl_tp_label"] == "TP").astype(float) * tp_bonus
    sl_penalty_arr = (df["sl_tp_label"] == "SL").astype(float) * sl_penalty
    whale_bonus_arr = df["whale_activity"].astype(bool).astype(float) * whale_bonus

    df["conf_reward"] = conf_reward
    df["ehp_penalty"] = -ehp_penalty
    df["tp_bonus"] = tp_bonus_arr
    df["sl_penalty"] = sl_penalty_arr
    df["whale_bonus"] = whale_bonus_arr

    df["reward"] = base_reward + tp_bonus_arr + sl_penalty_arr + whale_bonus_arr
    df["predicted_class"] = pred_classes
    df["confidence"] = confidence

    # === Optional Save ===
    if out_file:
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        save_cols = [
            "timestamp", "predicted_class", "label", "reward", "confidence",
            "conf_reward", "ehp_penalty", "tp_bonus", "sl_penalty", "whale_bonus",
            "ehp", "sl_tp_label", "whale_activity"
        ]
        df.reset_index()[save_cols].to_csv(out_file, index=False)
        print(f"✅ Reward-shaped predictions saved to: {out_file} | Shape: {df.shape}")

    return df

# === Live Runtime Reward Function ===
def compute_reward(obs, action, next_obs, raw_reward, sl_tp_label=None, whale_activity=None, config=None):
    reward = raw_reward
    if config is None:
        config = load_config()

    if whale_activity:
        reward += config.get("whale_bonus", 0.5)
    if sl_tp_label == "TP":
        reward += config.get("tp_bonus", 1.0)
    elif sl_tp_label == "SL":
        reward += config.get("sl_penalty", -1.0)
    return reward

# === CLI for Offline Shaping ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="15")
    args = parser.parse_args()

    symbol = args.symbol
    interval = args.interval

    pred_file = f"Neuronova/prediction/{symbol}/{interval}m/meta.csv"
    label_file = f"Neuronova/data/{symbol}/{interval}/labeled.csv"
    out_file = f"Neuronova/reward/{symbol}/{interval}m/meta_reward.csv"
    config_path = "Neuronova/config/reward_config.yaml"

    config = load_config(config_path, symbol=symbol)
    df = shape_rewards(pred_file, label_file, out_file, config=config)

    print(df[["predicted_class", "label", "reward", "confidence"]].head())
    print("\n📊 Class-wise Reward Stats:")
    print(df.groupby("label")["reward"].describe())
