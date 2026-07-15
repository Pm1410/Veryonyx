import os
import glob
import pandas as pd
import numpy as np

base_dir = "data/processed"
symbols = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

output_lines = ["# OOF Predictions Correlation Score (Per Symbol)\n"]

for symbol in sorted(symbols):
    interval_dirs = glob.glob(f"{base_dir}/{symbol}/*")
    for interval_dir in interval_dirs:
        if not os.path.isdir(interval_dir): continue
        interval = os.path.basename(interval_dir)
        preds_dir = os.path.join(interval_dir, "soft_preds")
        
        if not os.path.exists(preds_dir): continue
        
        parquet_files = glob.glob(f"{preds_dir}/*.parquet")
        csv_files = glob.glob(f"{preds_dir}/*.csv")
        all_files = parquet_files + csv_files
        
        if not all_files:
            continue
            
        dfs = []
        for f in all_files:
            model_name = os.path.basename(f).replace("_oof.parquet", "").replace("_oof.csv", "")
            try:
                if f.endswith(".parquet"):
                    df = pd.read_parquet(f)
                else:
                    df = pd.read_csv(f)
            except Exception as e:
                print(f"Error reading {f}: {e}")
                continue
                
            # handle timestamp
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                df = df.set_index("timestamp")
            elif df.index.name == "timestamp":
                df.index = pd.to_datetime(df.index, errors="coerce")
            else:
                if "index" in df.columns:
                    df = df.set_index("index")
                    df.index = pd.to_datetime(df.index, errors="coerce")
                    
            df = df[~df.index.duplicated(keep="first")]
            
            col_to_use = None
            # look for prob_up specifically
            if "prob_up" in df.columns: 
                col_to_use = "prob_up"
            elif "2" in df.columns: 
                col_to_use = "2"
            
            if col_to_use:
                s = df[col_to_use].rename(model_name)
                dfs.append(s)
                
        if len(dfs) > 1:
            merged = pd.concat(dfs, axis=1, join="inner")
            corr = merged.corr()
            
            output_lines.append(f"## Symbol: {symbol} | Interval: {interval}")
            output_lines.append(f"Models found: {len(dfs)}")
            output_lines.append("\n" + corr.round(3).to_markdown() + "\n")
        else:
            output_lines.append(f"## Symbol: {symbol} | Interval: {interval}")
            output_lines.append(f"Not enough models with prob_up. Found: {len(dfs)}\n")

with open("oof_correlations_all.md", "w") as f:
    f.write("\n".join(output_lines))
