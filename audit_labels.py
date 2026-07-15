import pandas as pd
import os

symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
interval = "15m"
base_path = "Neuronova/data"

print(f"{'Symbol':<10} | {'Neutral %':<10} | {'Imbalance %':<12} | {'Status'}")
print("-" * 50)

for sym in symbols:
    path = os.path.join(base_path, sym, interval, "labeled.parquet")
    if not os.path.exists(path):
        print(f"{sym:<10} | {'N/A':<10} | {'N/A':<12} | ❌ File missing")
        continue
        
    try:
        df = pd.read_parquet(path)
        dist = df['target'].value_counts(normalize=True) * 100
        neutral = dist.get(1, 0)
        short = dist.get(0, 0)
        long_pct = dist.get(2, 0)
        imbalance = abs(short - long_pct)
        
        status = "✅ OK"
        if not (15 <= neutral <= 35):
            status = "❌ FAIL (Neutral)"
        elif imbalance >= 10:
            status = "❌ FAIL (Imbalance)"
            
        print(f"{sym:<10} | {neutral:>8.1f}% | {imbalance:>10.1f}% | {status}")
    except Exception as e:
        print(f"{sym:<10} | {'Error':<10} | {'Error':<12} | ❌ {str(e)[:20]}")
