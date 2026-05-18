import pandas as pd
import os

def fetch_macro_data(macro_dir: str = "data/macro") -> pd.DataFrame:
    """
    Fetch and merge macroeconomic or external sentiment features.
    
    Parameters:
    - macro_dir: directory where macro CSVs are stored (default: 'data/macro')

    Expected Files (optional):
    - btc_dominance.csv
    - vix.csv
    - dxy.csv
    - fed_rate.csv
    - sentiment_score.csv

    Each CSV must have: ['timestamp', 'value']

    Returns:
    - Merged DataFrame with timestamp and macro features
    """
    macro_features = {}

    # === Define optional macro indicators ===
    sources = {
        "btc_dominance": "btc_dominance.csv",
        "vix": "vix.csv",
        "dxy": "dxy.csv",
        "fed_rate": "fed_rate.csv",
        "sentiment_score": "sentiment_score.csv",
    }

    for feature_name, file_name in sources.items():
        path = os.path.join(macro_dir, file_name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.rename(columns={"value": feature_name})
            macro_features[feature_name] = df
        else:
            print(f"[INFO] Macro file not found: {file_name} — Skipping.")

    # === Merge all macro features on timestamp ===
    if not macro_features:
        print("[WARNING] No macro data found.")
        return pd.DataFrame()

    merged = list(macro_features.values())[0]
    for name, df in list(macro_features.items())[1:]:
        merged = pd.merge_asof(
            merged.sort_values("timestamp"),
            df.sort_values("timestamp"),
            on="timestamp",
            direction="backward"
        )
    merged = merged.reset_index(drop=True)
    return merged
