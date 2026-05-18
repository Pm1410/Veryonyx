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


def detect_volatility_regime(df: pd.DataFrame,
                             method: str = "kmeans",
                             n_regimes: int = 3,
                             vol_window: int = 20,
                             use_atr: bool = False) -> pd.DataFrame:
    """
    Detects volatility regimes in price data.

    Parameters:
    - df: OHLCV DataFrame
    - method: clustering method ('kmeans')
    - n_regimes: number of regimes to classify into
    - vol_window: lookback window for volatility metric
    - use_atr: if True, use ATR instead of log return std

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

    # Replace deprecated fillna method
    df['volatility_metric'] = df['volatility_metric'].bfill()

    # Drop NA before clustering
    X = df[['volatility_metric']].dropna()

    if method == "kmeans":
        model = KMeans(n_clusters=n_regimes, random_state=42)
        regimes = model.fit_predict(X)
        df.loc[X.index, 'volatility_regime'] = regimes
    else:
        raise NotImplementedError(f"❌ Clustering method '{method}' not implemented")

    # Remap regimes to ordered (low → high)
    regime_means = df.groupby('volatility_regime')['volatility_metric'].mean()
    ordered = regime_means.sort_values().index
    mapping = {old: new for new, old in enumerate(ordered)}
    df['volatility_regime'] = df['volatility_regime'].map(mapping)

    df['volatility_regime'] = df['volatility_regime'].astype(int)

    return df
