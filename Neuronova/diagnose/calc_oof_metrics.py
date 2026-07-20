#!/usr/bin/env python3
"""
Diagnostic script to calculate average probabilities, decision percentages,
precision, and recall for all Out-Of-Fold (OOF) model files across all symbols.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from tabulate import tabulate
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def get_neuronova_base():
    """Dynamically resolve the Neuronova base directory."""
    curr = os.path.abspath(os.getcwd())
    for _ in range(5):
        if os.path.basename(curr) == "Neuronova":
            return curr
        if os.path.exists(os.path.join(curr, "Neuronova")):
            return os.path.join(curr, "Neuronova")
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent
    return "/home/prateek/Code/personal/Veryonyx/Neuronova"

def load_labels(base_dir, symbol, interval):
    """Load target labels from labeled_elite.parquet or labeled.parquet."""
    path_elite = os.path.join(base_dir, "data", symbol, interval, "labeled_elite.parquet")
    path_regular = os.path.join(base_dir, "data", symbol, interval, "labeled.parquet")
    
    for path in [path_elite, path_regular]:
        if os.path.exists(path):
            try:
                df = pd.read_parquet(path, columns=["timestamp", "target"])
                if "target" in df.columns:
                    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
                    return df, os.path.basename(path)
            except Exception as e:
                print(f"  [WARN] Failed to load labels from {path}: {e}")
    return None, None

def main():
    base_dir = get_neuronova_base()
    processed_dir = os.path.join(base_dir, "data", "processed")
    
    if not os.path.exists(processed_dir):
        print(f"Error: Processed data directory not found at {processed_dir}")
        sys.exit(1)
        
    print(f"Scanning for OOF files in: {processed_dir}")
    
    # Find all OOF files recursively
    search_pattern = os.path.join(processed_dir, "**", "soft_preds", "*oof*.parquet")
    oof_paths = glob.glob(search_pattern, recursive=True)
    
    if not oof_paths:
        print("No OOF parquet files found.")
        sys.exit(0)
        
    print(f"Found {len(oof_paths)} OOF files. Processing...")
    
    # Group OOF files by (symbol, interval)
    grouped_files = {}
    for path in oof_paths:
        parts = path.split(os.sep)
        try:
            # path is like .../processed/{symbol}/{interval}/soft_preds/{model}_oof.parquet
            idx = parts.index("processed")
            symbol = parts[idx + 1]
            interval = parts[idx + 2]
            key = (symbol, interval)
            if key not in grouped_files:
                grouped_files[key] = []
            grouped_files[key].append(path)
        except (ValueError, IndexError):
            continue
            
    markdown_content = []
    markdown_content.append("# Out-Of-Fold (OOF) Models Diagnostic Report")
    markdown_content.append(f"Base Directory: `{base_dir}`\n")
    
    # Process each symbol & interval group
    for (symbol, interval), paths in sorted(grouped_files.items()):
        header = f"=== Symbol: {symbol} | Interval: {interval} ==="
        print("\n" + "=" * len(header))
        print(header)
        print("=" * len(header))
        
        markdown_content.append(f"## {symbol} - {interval}")
        
        # Load labels for this symbol/interval
        labels_df, label_file_name = load_labels(base_dir, symbol, interval)
        if labels_df is None:
            print(f"  [ERROR] No labeled dataset found for {symbol} {interval}. Skipping group.")
            markdown_content.append(f"*Error: No labeled dataset found for this symbol/interval.*\n")
            continue
            
        print(f"Loaded {len(labels_df):,} labels from {label_file_name}")
        markdown_content.append(f"Loaded {len(labels_df):,} labels from `{label_file_name}`\n")
        
        table_rows = []
        for path in sorted(paths):
            model_name = os.path.basename(path).replace("_oof.parquet", "").replace(".parquet", "")
            try:
                # Load predictions
                preds_df = pd.read_parquet(path)
                required_cols = ["timestamp", "prob_down", "prob_neutral", "prob_up"]
                if not all(col in preds_df.columns for col in required_cols):
                    print(f"  [WARN] {model_name} missing required columns. Skipping.")
                    continue
                    
                preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"]).dt.tz_localize(None)
                
                # Align data
                merged = pd.merge(preds_df, labels_df, on="timestamp", how="inner")
                if len(merged) < 10:
                    print(f"  [WARN] {model_name} has too few overlapping samples ({len(merged)}). Skipping.")
                    continue
                    
                # 1. Average probabilities
                avg_down = merged["prob_down"].mean()
                avg_neutral = merged["prob_neutral"].mean()
                avg_up = merged["prob_up"].mean()
                
                # 2. Predicted class distributions
                probs = merged[["prob_down", "prob_neutral", "prob_up"]].values
                preds = np.argmax(probs, axis=1)
                y_true = merged["target"].astype(int).values
                
                total = len(merged)
                pct_down = (preds == 0).sum() / total * 100
                pct_neutral = (preds == 1).sum() / total * 100
                pct_up = (preds == 2).sum() / total * 100
                
                # 3. Precision, Recall, F1 for Down(0), Neutral(1), Up(2)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_true, preds, labels=[0, 1, 2], zero_division=0
                )
                
                # 4. Directional Accuracy (ignoring cases where true is Neutral or predicted is Neutral)
                dir_mask = (y_true != 1) & (preds != 1)
                if dir_mask.sum() > 0:
                    dir_acc = accuracy_score(y_true[dir_mask], preds[dir_mask]) * 100
                    dir_acc_str = f"{dir_acc:.2f}%"
                else:
                    dir_acc_str = "N/A"
                    
                # Build strings for combined display to keep table compact but readable
                prob_str = f"{avg_down:.3f} / {avg_neutral:.3f} / {avg_up:.3f}"
                pred_pct_str = f"{pct_down:.1f}% / {pct_neutral:.1f}% / {pct_up:.1f}%"
                prec_str = f"{precision[0]:.3f} / {precision[1]:.3f} / {precision[2]:.3f}"
                rec_str = f"{recall[0]:.3f} / {recall[1]:.3f} / {recall[2]:.3f}"
                f1_str = f"{f1[0]:.3f} / {f1[1]:.3f} / {f1[2]:.3f}"
                
                table_rows.append([
                    model_name,
                    prob_str,
                    pred_pct_str,
                    prec_str,
                    rec_str,
                    f1_str,
                    dir_acc_str,
                    f"{total:,}"
                ])
                
            except Exception as e:
                print(f"  [ERROR] Failed to process {model_name}: {e}")
                
        headers = [
            "Model Name", 
            "Avg Prob\n(Down/Neut/Up)", 
            "Pred Share\n(Down/Neut/Up)", 
            "Precision\n(Down/Neut/Up)", 
            "Recall\n(Down/Neut/Up)", 
            "F1-Score\n(Down/Neut/Up)",
            "Dir Acc",
            "Samples"
        ]
        
        if table_rows:
            # Print to stdout
            print(tabulate(table_rows, headers=headers, tablefmt="grid"))
            
            # Add to markdown report
            md_headers = [h.replace("\n", " ") for h in headers]
            markdown_content.append(tabulate(table_rows, headers=md_headers, tablefmt="github"))
            markdown_content.append("\n")
        else:
            print("  No valid models successfully processed for this symbol.")
            markdown_content.append("*No valid models successfully processed.*\n")
            
    # Write markdown report
    diagnose_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(diagnose_dir, "oof_metrics_report.md")
    try:
        with open(report_path, "w") as f:
            f.write("\n".join(markdown_content))
        print(f"\nSaved detailed markdown report to: {report_path}")
    except Exception as e:
        print(f"Failed to write markdown report to {report_path}: {e}")

if __name__ == "__main__":
    main()
