import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

def compute_rolling_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Computes rolling log return volatility over a given window.

    Parameters:
    - df: DataFrame with 'close' column
    - window: Lookback window size

    Returns:
    - Series of rolling volatility values
    """
    log_return = np.log(df['close'] / df['close'].shift(1))
    return log_return.rolling(window).std()


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Computes Average True Range (ATR) as a volatility proxy.

    Parameters:
    - df: DataFrame with 'high', 'low', 'close' columns
    - window: Lookback window size

    Returns:
    - Series of ATR values
    """
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift(1))
    low_close = np.abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(window).mean()
    return atr


import os
import joblib

MODEL_SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "models_trained"))
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def detect_volatility_regime(df: pd.DataFrame,
                             method: str = "kmeans",
                             n_regimes: int = 3,
                             vol_window: int = 20,
                             use_atr: bool = False,
                             fit_regime: bool = False,
                             symbol: str = "BTCUSDT") -> pd.DataFrame:
    """
    Detects volatility regimes in price data.

    Parameters:
    - df: OHLCV DataFrame
    - method: clustering method ('kmeans')
    - n_regimes: number of regimes to classify into
    - vol_window: lookback window for volatility metric
    - use_atr: if True, use ATR instead of log return std
    - fit_regime: if True, retrain and save volatility cluster centers.
    - symbol: symbol string to suffix-save models.

    Returns:
    - Modified DataFrame with:
        - 'volatility_metric'
        - 'volatility_regime'
    """

    df = df.copy()

    if use_atr:
        df['volatility_metric'] = compute_atr(df, vol_window)
    else:
        df['volatility_metric'] = compute_rolling_volatility(df, vol_window)

    df['volatility_metric'] = df['volatility_metric'].bfill()
    X = df[['volatility_metric']].dropna()

    centers_path = os.path.join(MODEL_SAVE_DIR, f"volatility_centers_{symbol}.pkl")

    if fit_regime:
        if method == "kmeans":
            model = KMeans(n_clusters=n_regimes, random_state=42)
            model.fit(X)
            # Extract and sort cluster centers to ensure low -> high mapping
            centers = np.sort(model.cluster_centers_.flatten())
            joblib.dump(centers, centers_path)
            print(f"[📈] Saved volatility cluster centers for {symbol}: {centers}")
        else:
            raise NotImplementedError(f"❌ Clustering method '{method}' not implemented")
    else:
        # Load pre-trained centers
        try:
            centers = joblib.load(centers_path)
        except FileNotFoundError:
            print(f"[⚠️] Volatility centers file for {symbol} not found! Fitting new centers on input.")
            model = KMeans(n_clusters=n_regimes, random_state=42)
            model.fit(X)
            centers = np.sort(model.cluster_centers_.flatten())
            joblib.dump(centers, centers_path)

    # Assign regime based on distance to sorted centers (0 = lowest, 2 = highest)
    # distance to each center: shape (len(df), n_regimes)
    metrics = df['volatility_metric'].values[:, np.newaxis]
    distances = np.abs(metrics - centers)
    regimes = np.argmin(distances, axis=1)

    df['volatility_regime'] = regimes
    df['volatility_regime'] = df['volatility_regime'].astype(int)

    return df
