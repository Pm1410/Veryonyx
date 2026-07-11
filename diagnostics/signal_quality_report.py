import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score
import logging

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
INTERVAL = "15m"
MODEL_OOF_FILES = {
    "king_meta": "king_meta_oof.parquet",
    "lgbm": "lgbm_ensemble_oof.parquet",
    "xgboost": "xgb_ensemble_oof.parquet",
    "catboost": "catboost_oof.parquet",
    "lstm": "lstm_ssl_ensemble_oof.parquet",
    "transformer": "transformer_ssl_adv_oof.parquet",
    "tft": "tft_ensemble_oof.parquet",
    "neuralode": "augmentedode_transformer_oof.parquet",
    "darwin_0": "darwin_0_oof.parquet",
}

def generate_report():
    print("=" * 80)
    print("🚦 NEURONOVA SIGNAL QUALITY REPORT 🚦")
    print("=" * 80)
    
    overall_pass = True
    
    for symbol in SYMBOLS:
        print(f"\n🚀 Symbol: {symbol}")
        label_path = f"data/{symbol}/{INTERVAL}/labeled.parquet"
        if not os.path.exists(label_path):
            logging.warning(f"Label file missing for {symbol}: {label_path}")
            continue
            
        labels_df = pd.read_parquet(label_path)
        if "timestamp" in labels_df.columns:
            labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"])
            labels_df = labels_df.set_index("timestamp")
        labels_df.index = pd.to_datetime(labels_df.index)
        
        if "target" not in labels_df.columns:
            logging.warning(f"Target column missing in {label_path}")
            continue
            
        labels_series = labels_df["target"].sort_index()
        
        for model_name, file_name in MODEL_OOF_FILES.items():
            pred_path = f"data/processed/{symbol}/{INTERVAL}/soft_preds/{file_name}"
            if not os.path.exists(pred_path):
                # check alt path
                pred_path = f"data/processed/{symbol}/{INTERVAL}/soft_preds/{model_name}.parquet"
                if not os.path.exists(pred_path):
                    continue
                    
            preds_df = pd.read_parquet(pred_path)
            if "timestamp" not in preds_df.columns:
                for cand in ("index", "Unnamed: 0"):
                    if cand in preds_df.columns:
                        preds_df = preds_df.rename(columns={cand: "timestamp"}); break
            preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"], errors="coerce")
            preds_df = preds_df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
            
            # Align data
            try:
                aligned = pd.concat([labels_series, preds_df[["prob_down", "prob_neutral", "prob_up"]]], axis=1, join="inner").dropna()
            except KeyError:
                continue
            
            if len(aligned) < 100:
                print(f"  [{model_name}] Not enough overlap data ({len(aligned)} rows)")
                continue
            
            y_true = aligned["target"].astype(int).values
            probs = aligned[["prob_down", "prob_neutral", "prob_up"]].values
            y_pred = np.argmax(probs, axis=1)
            
            # Distribution
            true_dist = np.bincount(y_true, minlength=3) / len(y_true) * 100
            pred_dist = np.bincount(y_pred, minlength=3) / len(y_pred) * 100
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
            
            # Directional metrics (ignore neutral predictions and neutral true labels)
            mask_dir = (y_true != 1) & (y_pred != 1)
            if mask_dir.sum() > 0:
                dir_acc = accuracy_score(y_true[mask_dir], y_pred[mask_dir])
            else:
                dir_acc = 0.0
                
            print(f"\n  📊 Model: {model_name} ({len(aligned)} rows)")
            print(f"     True Dist:  Short {true_dist[0]:.1f}% | Neutral {true_dist[1]:.1f}% | Long {true_dist[2]:.1f}%")
            print(f"     Pred Dist:  Short {pred_dist[0]:.1f}% | Neutral {pred_dist[1]:.1f}% | Long {pred_dist[2]:.1f}%")
            print("     Confusion Matrix (Rows: True, Cols: Pred [Short, Neutral, Long]):")
            for row in cm:
                print(f"       {row}")
                
            dir_acc_pct = dir_acc * 100
            status = "✅ PASS" if dir_acc_pct >= 52.0 else "❌ FAIL"
            if dir_acc_pct < 52.0:
                overall_pass = False
                
            print(f"     Directional Accuracy: {dir_acc_pct:.2f}%  {status}")

    if not overall_pass:
        print("\n❌ WARNING: One or more models failed the >52% directional accuracy gate.")
    else:
        print("\n✅ All models passed the >52% directional accuracy gate.")
        
if __name__ == "__main__":
    generate_report()
