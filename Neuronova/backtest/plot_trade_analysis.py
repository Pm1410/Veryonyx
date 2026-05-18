import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === CONFIG ===
PNL_CSV = "Neuronova/reporting/pnl_tp_sl_trailing.csv"  # or classification backtest
SOFT_PRED_CSV = "Neuronova/data/soft_preds/BTCUSDT_15m_soft.csv"  # optional

# === LOAD DATA ===
df = pd.read_csv(PNL_CSV)
use_softmax = os.path.exists(SOFT_PRED_CSV)

if use_softmax:
    probs_df = pd.read_csv(SOFT_PRED_CSV)
    df = df.iloc[-len(probs_df):].copy()
    df["confidence"] = probs_df[["class_0", "class_1", "class_2"]].max(axis=1)
else:
    df["confidence"] = None

# === CLEANING ===
df["pnl"] = df["pnl"].astype(float)
df["signal"] = df["signal"].astype(str)

# === PLOT 1: Distribution of Trade Outcomes ===
plt.figure(figsize=(8, 5))
sns.countplot(x="signal", data=df, order=["TP", "SL", "timeout"])
plt.title("Trade Outcome Distribution")
plt.ylabel("Number of Trades")
plt.xlabel("Exit Type")
plt.grid()
plt.tight_layout()
plt.show()

# === PLOT 2: PnL by Outcome ===
plt.figure(figsize=(8, 5))
sns.boxplot(x="signal", y="pnl", data=df, order=["TP", "SL", "timeout"])
plt.title("PnL by Trade Type")
plt.grid()
plt.tight_layout()
plt.show()

# === PLOT 3: Confidence vs Outcome ===
if use_softmax:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="signal", y="confidence", data=df, order=["TP", "SL", "timeout"])
    plt.title("Confidence vs Trade Result")
    plt.ylabel("Max Softmax Confidence")
    plt.grid()
    plt.tight_layout()
    plt.show()

# === PLOT 4: PnL Distribution ===
plt.figure(figsize=(8, 5))
sns.histplot(df["pnl"], bins=50, kde=True, color="green")
plt.title("Overall PnL Distribution")
plt.xlabel("PnL per Trade")
plt.grid()
plt.tight_layout()
plt.show()
