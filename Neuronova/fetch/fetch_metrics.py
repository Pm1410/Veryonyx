import os
import sys
import pandas as pd
import urllib.request
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

def fetch_day(symbol, date_str):
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{date_str}.zip"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as z:
                filename = z.namelist()[0]
                with z.open(filename) as f:
                    df = pd.read_csv(f)
                    return df
    except urllib.error.HTTPError as e:
        if e.code == 404:
            pass # Data just might not exist for this day (e.g. before listing)
        else:
            print(f"HTTPError {e.code} for {date_str}")
    except Exception as e:
        pass
        #print(f"Error {e} for {date_str}")
    return None

def main(symbol="SOLUSDT"):
    print(f"🚀 Fetching Historical Metrics (Open Interest, L/S Ratios) for {symbol}...")
    start_date = datetime(2021, 1, 1)
    end_date = datetime.now()
    delta = end_date - start_date
    dates = [(start_date + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(delta.days + 1)]
    
    print(f"Total days to check: {len(dates)}")
    
    dfs = []
    fetched = 0
    with ThreadPoolExecutor(max_workers=20) as executor:
        future_to_date = {executor.submit(fetch_day, symbol, date): date for date in dates}
        for i, future in enumerate(as_completed(future_to_date)):
            date = future_to_date[future]
            res = future.result()
            if res is not None:
                dfs.append(res)
                fetched += 1
            if (i+1) % 100 == 0:
                print(f"Processed {i+1}/{len(dates)} days... (Found {fetched} valid)")

    if not dfs:
        print("❌ Failed to fetch any metrics data.")
        return
        
    print("🧹 Aggregating and Resampling to 15m...")
    master_df = pd.concat(dfs, ignore_index=True)
    master_df['create_time'] = pd.to_datetime(master_df['create_time'])
    master_df = master_df.sort_values('create_time').drop_duplicates(subset=['create_time'])
    
    # Drop symbol
    master_df = master_df.drop(columns=['symbol'], errors='ignore')
    
    # Resample to 15m (taking the 'last' value in each 15m window)
    master_df = master_df.set_index('create_time')
    master_df = master_df.resample('15min').last().ffill()
    
    # Save
    out_dir = os.path.join("data", symbol, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "metrics.parquet")
    master_df.reset_index(names=['timestamp']).to_parquet(out_file, index=False)
    print(f"✅ Saved historical metrics to {out_file} (Rows: {len(master_df)})")

if __name__ == "__main__":
    main("SOLUSDT")
