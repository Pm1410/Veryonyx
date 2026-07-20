import os
import pandas as pd
import numpy as np

# === Config ===
ROOT = "." if os.path.basename(os.getcwd()) == "Neuronova" else "Neuronova"
DATA_FOLDER = os.path.join(ROOT, "data")
PROCESSED_FOLDER = os.path.join(ROOT, "data/processed")
SYMBOLS = ["SOLUSDT"]
TIMEFRAMES = ["15m"]

def load_rl_input_data(symbols=SYMBOLS, timeframes=TIMEFRAMES) -> dict:
    rl_data = {}
    for symbol in symbols:
        rl_data[symbol] = {}
        for tf in timeframes:
            label_path = os.path.join(DATA_FOLDER, symbol, tf, "labeled_elite.parquet")
            imagined_path = os.path.join(DATA_FOLDER, symbol, tf, "imagined_pnl.parquet")
            
            if not os.path.exists(label_path):
                print(f"⚠️ Missing paths for {symbol}-{tf}")
                continue
                
            try:
                df = pd.read_parquet(label_path)
                
                # Align timestamps
                if "timestamp" not in df.columns:
                    df = df.reset_index()
                    
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.set_index("timestamp").sort_index()
                
                # Merge Imagined PnL
                if os.path.exists(imagined_path):
                    df_imagined = pd.read_parquet(imagined_path)
                    if "timestamp" not in df_imagined.columns:
                        df_imagined = df_imagined.reset_index()
                    df_imagined["timestamp"] = pd.to_datetime(df_imagined["timestamp"])
                    df_imagined = df_imagined.set_index("timestamp").sort_index()
                    
                    df = df.join(df_imagined, how="left")
                    df["imagined_pnl"] = df["imagined_pnl"].fillna(0.0)
                    print(f"🔗 Merged Dreamer expected PnL for {symbol}-{tf}")
                else:
                    df["imagined_pnl"] = 0.0
                    print(f"⚠️ Dreamer expected PnL missing for {symbol}-{tf}, defaulting to 0.0")

                if df.empty:
                    continue
                
                # Ensure we have prob_up, prob_down, prob_neutral
                # Create synthetic ATR and regime if missing for now
                if "high" in df.columns and "low" in df.columns:
                    df["current_atr"] = (df["high"] - df["low"]).rolling(14).mean().fillna(0)
                else:
                    df["current_atr"] = 0.01
                    
                df["regime_state"] = 1.0 # default to 1 (normal)
                df["funding_rate"] = 0.0001
                
                rl_data[symbol][tf] = df.reset_index()
                print(f"✅ Loaded: {symbol}-{tf} | Shape: {df.shape}")
            except Exception as e:
                print(f"❌ Error processing {symbol}-{tf}: {e}")
                continue
                
        if not rl_data[symbol]:
            del rl_data[symbol]
            
    return rl_data

if __name__ == "__main__":
    load_rl_input_data()
