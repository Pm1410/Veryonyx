import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import kurtosis
from hurst import compute_Hc
import matplotlib.pyplot as plt

# === Config ===
DEFAULT_WINDOW = 100
DEFAULT_CLUSTERS = 4
OUTPUT_PATH = "Neuronova/data/processed"
REGIME_PATH = "Neuronova/regime"

REGIME_TAGS = {
    0: "bear",
    1: "bull",
    2: "sideways",
    3: "volatile"
}


# === Step 1: Feature Extraction ===
def compute_features(df, window=DEFAULT_WINDOW):
    returns = df['close'].pct_change().fillna(0)
    log_returns = np.log1p(returns)

    features = pd.DataFrame(index=df.index)
    features['volatility'] = returns.rolling(window).std()
    features['momentum'] = df['close'].pct_change(window)
    features['kurtosis'] = returns.rolling(window).apply(kurtosis, raw=True)
    features['hurst'] = returns.rolling(window).apply(
        lambda x: compute_Hc(x, kind='price', simplified=True)[0], raw=False)

    return features.dropna()


# === Step 2: Dimensionality Reduction ===
def reduce_dimensionality(features, n_components=3):
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(features)
    return reduced


# === Step 3: Clustering ===
def detect_regimes(features, n_clusters=DEFAULT_CLUSTERS, use_pca=True):
    data = reduce_dimensionality(features) if use_pca else features.values
    model = KMeans(n_clusters=n_clusters, random_state=42)
    regimes = model.fit_predict(data)
    return regimes


# === Step 4: Label DataFrame ===
def label_regimes(df, regimes):
    regime_series = pd.Series(regimes, index=df.index[-len(regimes):], name="regime_id")
    df = df.merge(regime_series, left_index=True, right_index=True, how='right')
    df["regime"] = df["regime_id"].map(REGIME_TAGS)
    return df


# === Step 5: Plot Utility ===
def plot_regimes(df, symbol="BTC", save=False):
    plt.figure(figsize=(15, 6))
    for regime in sorted(df['regime_id'].unique()):
        plt.plot(df[df['regime_id'] == regime].index,
                 df[df['regime_id'] == regime]['close'],
                 label=f'Regime {REGIME_TAGS.get(regime, regime)}')
    plt.title(f'{symbol} - Market Regimes')
    plt.legend()
    plt.grid()
    if save:
        plt.savefig(f"{symbol}_market_regimes.png")
    plt.show()


# === Full Pipeline ===
def run_market_regime_pipeline(df,
                               symbol="BTC",
                               tf="15m",
                               window=DEFAULT_WINDOW,
                               clusters=DEFAULT_CLUSTERS,
                               use_pca=True,
                               plot=False,
                               save_path=None):
    features = compute_features(df, window=window)
    regimes = detect_regimes(features, n_clusters=clusters, use_pca=use_pca)
    labeled_df = label_regimes(df, regimes)

    if plot:
        plot_regimes(labeled_df, symbol=symbol)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        labeled_df.to_csv(save_path)
        print(f"✅ Regime-labeled data saved to: {save_path}")

    # Save latest regime to shared file
    latest_regime = labeled_df["regime"].iloc[-1]
    os.makedirs(REGIME_PATH, exist_ok=True)
    with open(f"{REGIME_PATH}/{symbol}_{tf}_last.txt", "w") as f:
        f.write(latest_regime)
    print(f"📊 Last detected regime: {latest_regime}")

    return labeled_df


# === Runtime Regime Detection Function ===
def detect_current_regime_from_df(df_recent,
                                  window=DEFAULT_WINDOW,
                                  clusters=DEFAULT_CLUSTERS,
                                  use_pca=True):
    features = compute_features(df_recent, window=window)
    regimes = detect_regimes(features, n_clusters=clusters, use_pca=use_pca)
    regime_id = regimes[-1]
    return REGIME_TAGS.get(regime_id, "unknown")


# === CLI Usage ===
if __name__ == "__main__":
    symbol = "BTCUSDT"
    tf = "15m"
    df_path = f"{OUTPUT_PATH}/{symbol}_{tf}.csv"
    df = pd.read_csv(df_path, parse_dates=["timestamp"], index_col="timestamp")

    output_path = f"{OUTPUT_PATH}/{symbol}_{tf}_with_regimes.csv"
    labeled = run_market_regime_pipeline(df,
                                         symbol=symbol,
                                         tf=tf,
                                         window=100,
                                         clusters=4,
                                         use_pca=True,
                                         plot=True,
                                         save_path=output_path)
