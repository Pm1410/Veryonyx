import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib
import os
from sklearn.cluster import KMeans

MODEL_SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "models_trained"))
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


def extract_latent_features(df: pd.DataFrame, n_components: int = 5) -> pd.DataFrame:
    """
    Applies PCA to reduce high-dimensional features into latent components.

    Parameters:
    - df: Input DataFrame with numerical features
    - n_components: Number of PCA components to retain

    Returns:
    - DataFrame with PCA components + 'timestamp'
    """
    df = df.copy()

    if "timestamp" not in df.columns:
        raise ValueError("❌ 'timestamp' column is required for latent feature extraction.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("❌ No numerical features found for PCA.")

    df_clean = df.dropna(subset=numeric_cols).copy()
    if df_clean.empty:
        raise ValueError("❌ PCA input is empty after dropping NaNs.")

    # Normalize input data
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean[numeric_cols])

    # PCA transformation
    pca = PCA(n_components=n_components, random_state=42)
    latent = pca.fit_transform(scaled)

    # Result with timestamp
    latent_df = pd.DataFrame(latent, columns=[f"latent_pc_{i+1}" for i in range(n_components)])
    latent_df["timestamp"] = df_clean["timestamp"].values

    return latent_df


def train_and_save_regime_model(df: pd.DataFrame, n_latent_features: int = 5, n_states: int = 3, method: str = "gmm", symbol: str = "BTCUSDT"):
    if "timestamp" not in df.columns:
        raise ValueError("❌ 'timestamp' required.")

    # 1. Train PCA
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Filter out columns that are not stable features
    ignore_cols = ["timestamp", "latent_regime", "volatility_regime"]
    numeric_cols = [c for c in numeric_cols if c not in ignore_cols]
    
    df_clean = df.dropna(subset=numeric_cols).copy()
    
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean[numeric_cols])
    
    pca = PCA(n_components=n_latent_features, random_state=42)
    latent = pca.fit_transform(scaled)

    # 2. Train Clustering Models
    if method == "gmm":
        model = GaussianMixture(n_components=n_states, random_state=42)
    else:
        model = KMeans(n_clusters=n_states, random_state=42)

    model.fit(latent)

    # 3. Save Artifacts for Live Inference
    joblib.dump(scaler, os.path.join(MODEL_SAVE_DIR, f"regime_scaler_{symbol}.pkl"))
    joblib.dump(pca, os.path.join(MODEL_SAVE_DIR, f"regime_pca_{symbol}.pkl"))
    joblib.dump(model, os.path.join(MODEL_SAVE_DIR, f"regime_{method}_{symbol}.pkl"))
    joblib.dump(numeric_cols, os.path.join(MODEL_SAVE_DIR, f"regime_features_{symbol}.pkl"))
    print(f"[🧠] Trained and SAVED PCA + {method.upper()} + features list ({len(numeric_cols)} cols) for {symbol} to {MODEL_SAVE_DIR}")

    # 4. Attach to Historical Data
    regime_labels = model.predict(latent)
    latent_df = pd.DataFrame(latent, columns=[f"latent_pc_{i+1}" for i in range(n_latent_features)])
    latent_df["timestamp"] = df_clean["timestamp"].values
    
    df = pd.merge_asof(df.sort_values("timestamp"), latent_df.sort_values("timestamp"), on="timestamp", direction="backward")
    df.loc[df_clean.index, "latent_regime"] = regime_labels
    df["latent_regime"] = df["latent_regime"].astype("Int64")
    return df

def apply_saved_regime_model(df: pd.DataFrame, n_latent_features: int = 5, method: str = "gmm", symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Applies the pre-trained scaling, PCA, and GMM models to the dataframe without refitting."""
    try:
        scaler = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_scaler_{symbol}.pkl"))
        pca = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_pca_{symbol}.pkl"))
        model = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_{method}_{symbol}.pkl"))
        numeric_cols = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_features_{symbol}.pkl"))
    except FileNotFoundError:
        print(f"[⚠️] Saved regime models for {symbol} not found! Fitting new model instead.")
        return train_and_save_regime_model(df, n_latent_features, method=method, symbol=symbol)

    df = df.copy()
    
    # Ensure all required features are present
    missing = [col for col in numeric_cols if col not in df.columns]
    if missing:
        # If columns are missing, we fall back to filling them with 0.0
        for col in missing:
            df[col] = 0.0
            
    df_clean = df.copy()
    df_clean[numeric_cols] = df_clean[numeric_cols].ffill().fillna(0.0)

    scaled = scaler.transform(df_clean[numeric_cols])
    latent = pca.transform(scaled)
    regime_labels = model.predict(latent)

    latent_df = pd.DataFrame(latent, columns=[f"latent_pc_{i+1}" for i in range(n_latent_features)])
    latent_df["timestamp"] = df["timestamp"].values

    df = pd.merge_asof(df.sort_values("timestamp"), latent_df.sort_values("timestamp"), on="timestamp", direction="backward")
    df["latent_regime"] = regime_labels
    df["latent_regime"] = df["latent_regime"].astype("Int64")
    return df

def predict_live_regime(live_row: dict, method: str = "gmm", symbol: str = "BTCUSDT") -> int:
    """O(1) continuous inference for live websocket ticks."""
    try:
        scaler = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_scaler_{symbol}.pkl"))
        pca = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_pca_{symbol}.pkl"))
        model = joblib.load(os.path.join(MODEL_SAVE_DIR, f"regime_{method}_{symbol}.pkl"))
    except FileNotFoundError:
        print(f"[⚠️] Regime models for {symbol} not found! Defaulting to regime 0.")
        return 0

    df_live = pd.DataFrame([live_row])
    numeric_cols = [col for col in df_live.columns if isinstance(df_live[col].iloc[0], (int, float))]
    
    scaled = scaler.transform(df_live[numeric_cols])
    latent = pca.transform(scaled)
    regime = model.predict(latent)[0]
    return int(regime)
