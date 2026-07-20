import os
import glob
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

def compute_correlations():
    symbols = ["AVAXUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "SOLUSDT"]
    interval = "15m"
    
    print("🔄 Loading price data for all symbols...")
    price_series = {}
    for symbol in symbols:
        path = f"data/{symbol}/{interval}/labeled_elite.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            if "timestamp" in df.columns:
                df = df.set_index("timestamp")
            df.index = pd.to_datetime(df.index)
            # Calculate 15m return
            returns = df["close"].pct_change().dropna()
            price_series[symbol] = returns
        else:
            print(f"⚠️ Price data missing for {symbol}")
            
    # Merge price returns
    if price_series:
        merged_prices = pd.concat(price_series, axis=1, join="inner")
        price_corr = merged_prices.corr()
        print("\n📈 Price Returns Correlation Matrix (15-minute intervals):")
        print(price_corr.round(4).to_markdown())
        price_corr.to_csv("reporting/price_correlation_matrix.csv")
    else:
        price_corr = None
        
    print("\n🔄 Loading King Meta predictions for all symbols...")
    pred_series = {}
    for symbol in symbols:
        path = f"data/processed/{symbol}/{interval}/soft_preds/king_meta_oof.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            if "timestamp" in df.columns:
                df = df.set_index("timestamp")
            df.index = pd.to_datetime(df.index)
            df = df[~df.index.duplicated(keep="first")]
            # We can correlate prob_up, or prediction direction bias (prob_up - prob_down)
            bias = df["prob_up"] - df["prob_down"]
            pred_series[symbol] = bias
        else:
            print(f"⚠️ Predictions missing for {symbol}")
            
    # Merge predictions
    if pred_series:
        merged_preds = pd.concat(pred_series, axis=1, join="inner")
        pred_corr = merged_preds.corr()
        print("\n🧠 King Meta Predictions (Directional Bias) Correlation Matrix:")
        print(pred_corr.round(4).to_markdown())
        pred_corr.to_csv("reporting/predictions_correlation_matrix.csv")
    else:
        pred_corr = None
        
    # Save a markdown report
    os.makedirs("reporting", exist_ok=True)
    report_path = "reporting/symbol_correlation_report.md"
    with open(report_path, "w") as f:
        f.write("# 📊 Cross-Symbol Correlation Report\n\n")
        f.write("This report displays the correlation matrices of asset returns and model predictions across the 6 traded symbols.\n\n")
        
        if price_corr is not None:
            f.write("## 📈 Price Returns Correlation Matrix (15m returns)\n")
            f.write("> **Description**: Pearson correlation of 15-minute log/percentage returns. Shows underlying market integration and beta relationships.\n\n")
            f.write(price_corr.round(4).to_markdown() + "\n\n")
            
        if pred_corr is not None:
            f.write("## 🧠 King Meta Predictions Correlation Matrix\n")
            f.write("> **Description**: Pearson correlation of the directional probability bias (`prob_up - prob_down`). Shows how correlated the ensemble models' predictions are across assets.\n\n")
            f.write(pred_corr.round(4).to_markdown() + "\n\n")
            
    print(f"\n💾 Correlation report saved to {report_path}")

if __name__ == "__main__":
    compute_correlations()
