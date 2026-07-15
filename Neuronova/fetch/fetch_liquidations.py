import os
import sys
import pandas as pd
import requests
import time
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

def fetch_liquidations_for_symbol(symbol="BTCUSDT"):
    print(f"🚀 Fetching Historical Liquidations for {symbol} via Bybit API...")
    
    # Bybit API endpoint for liquidations
    url = "https://api.bybit.com/v5/market/liquidations"
    
    # Start from 1 year ago to avoid hitting pagination walls immediately, or go back further if needed
    start_time = int((datetime.now() - timedelta(days=365)).timestamp() * 1000)
    end_time = int(datetime.now().timestamp() * 1000)
    
    all_liquidations = []
    
    current_start = start_time
    
    while current_start < end_time:
        params = {
            "category": "linear",
            "symbol": symbol,
            "startTime": current_start,
            "limit": 1000
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            if data.get("retCode") == 0 and data.get("result", {}).get("list"):
                batch = data["result"]["list"]
                all_liquidations.extend(batch)
                
                # Update current_start to the last timestamp in the batch + 1ms to paginate
                last_timestamp = int(batch[-1]["updatedTime"])
                
                if last_timestamp <= current_start:
                    # Failsafe to prevent infinite loop if API returns the exact same timestamp
                    current_start += 60000 
                else:
                    current_start = last_timestamp + 1
                    
                print(f"Fetched {len(batch)} liquidations... (Total: {len(all_liquidations)})")
                
                # Respect rate limits
                time.sleep(0.1)
            else:
                # No more data in this window or error
                print(f"Empty batch or reached end. Message: {data.get('retMsg')}")
                break
                
        except Exception as e:
            print(f"Error fetching liquidations: {e}")
            time.sleep(5)
            # Retry
            continue

    if not all_liquidations:
        print(f"❌ No liquidations found for {symbol}.")
        return

    # Process into DataFrame
    df = pd.DataFrame(all_liquidations)
    df['timestamp'] = pd.to_datetime(df['updatedTime'].astype(float), unit='ms')
    df['size'] = df['size'].astype(float)
    df['price'] = df['price'].astype(float)
    df['value'] = df['size'] * df['price']
    
    # Map sides correctly: Bybit returns 'Buy' for short liquidations and 'Sell' for long liquidations
    df['side'] = df['side'].map({'Buy': 'Short', 'Sell': 'Long'})
    
    # Resample to 15m intervals
    df.set_index('timestamp', inplace=True)
    
    longs = df[df['side'] == 'Long']['value'].resample('15min').sum()
    shorts = df[df['side'] == 'Short']['value'].resample('15min').sum()
    
    resampled_df = pd.DataFrame({
        'liquidation_long_15m': longs,
        'liquidation_short_15m': shorts
    }).fillna(0.0)
    
    resampled_df.reset_index(inplace=True)
    
    # Save to data directory
    out_dir = os.path.join("data", symbol, "liquidations")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "liquidations.parquet")
    
    resampled_df.to_parquet(out_file, index=False)
    print(f"✅ Saved historical liquidations to {out_file} (Rows: {len(resampled_df)})")

def main():
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
    for sym in symbols:
        fetch_liquidations_for_symbol(sym)

if __name__ == "__main__":
    main()
