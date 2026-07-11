import os
import sys
import glob
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
import logging

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 🛡️ %(message)s")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
INTERVAL = "15m"

def apply_gate():
    for symbol in SYMBOLS:
        label_path = f"data/{symbol}/{INTERVAL}/labeled.parquet"
        if not os.path.exists(label_path):
            continue
            
        labels_df = pd.read_parquet(label_path)
        if "timestamp" in labels_df.columns:
            labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"])
            labels_df = labels_df.set_index("timestamp")
        labels_df.index = pd.to_datetime(labels_df.index)
        labels_series = labels_df["target"].sort_index()
        
        preds_dir = f"data/processed/{symbol}/{INTERVAL}/soft_preds"
        if not os.path.exists(preds_dir):
            continue
            
        for pred_file in glob.glob(f"{preds_dir}/*_oof.parquet"):
            if "king_meta" in pred_file:
                continue # don't prune the king itself
                
            preds_df = pd.read_parquet(pred_file)
            if "timestamp" not in preds_df.columns:
                for cand in ("index", "Unnamed: 0"):
                    if cand in preds_df.columns:
                        preds_df = preds_df.rename(columns={cand: "timestamp"}); break
            preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"], errors="coerce")
            preds_df = preds_df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
            
            try:
                aligned = pd.concat([labels_series, preds_df[["prob_down", "prob_neutral", "prob_up"]]], axis=1, join="inner").dropna()
            except KeyError:
                continue
                
            if len(aligned) < 100:
                continue
                
            y_true = aligned["target"].astype(int).values
            probs = aligned[["prob_down", "prob_neutral", "prob_up"]].values
            y_pred = np.argmax(probs, axis=1)
            
            mask_dir = (y_true != 1) & (y_pred != 1)
            dir_acc = accuracy_score(y_true[mask_dir], y_pred[mask_dir]) if mask_dir.sum() > 0 else 0.0
            
            if dir_acc < 0.52:
                logging.warning(f"❌ Pruning {os.path.basename(pred_file)} in {symbol} - Directional Acc: {dir_acc:.2%} < 52%")
                os.remove(pred_file)
            else:
                logging.info(f"✅ Kept {os.path.basename(pred_file)} in {symbol} - Directional Acc: {dir_acc:.2%} >= 52%")

if __name__ == "__main__":
    apply_gate()
