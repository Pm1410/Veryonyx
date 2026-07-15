import pandas as pd
import numpy as np

try:
    df = pd.read_parquet('data/BTCUSDT/15m/labeled.parquet')
    print("Label distribution:")
    print(df['target'].value_counts(normalize=True))
except Exception as e:
    print(e)
