import pandas as pd
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
sys.path.insert(0, PROJECT_ROOT)

from Neuronova.features.feature_engineering import build_all_features

tf = "15m"
sym = "AVAXUSDT"
raw_path = os.path.join("Neuronova", "data", sym, tf, "raw.parquet")
df = pd.read_parquet(raw_path)

# Build features and save to indicators_mtf.parquet
df = build_all_features(df, symbol=sym, timeframe=tf, save_root=os.path.join("Neuronova", "data"), fit_regime=False)

# Need to label it again so it has target
from Neuronova.labeling.label_all_features import process_symbol
process_symbol(sym, tf, base_path="Neuronova/data", tp_mult=3.0, sl_mult=2.0)
