import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import spearmanr
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import warnings

warnings.filterwarnings('ignore')

SYMBOLS = ["BNBUSDT","BTCUSDT","ETHUSDT","SOLUSDT","DOGEUSDT","AVAXUSDT"]
TIMEFRAME = "15m"
MAX_FEATURES = 60
CORR_THRESHOLD = 0.85

def engineer_stationary_features(df):
    """Applies on-the-fly transformations to make raw price features stationary."""
    new_df = df.copy()
    print("   -> Applying relative distance transformations...")
    
    # 1. Price distance transformations across all timeframes
    for tf in ["", "_1h", "_4h", "_1d"]:
        close_col = f"close{tf}" if tf else "close"
        if close_col in df.columns:
            # Distance to EMAs
            for period in [12, 26, 50, 200]:
                ema_col = f"ema_{period}{tf}"
                if ema_col in df.columns:
                    new_df[f"dist_{ema_col}"] = (df[close_col] - df[ema_col]) / (df[ema_col] + 1e-8)
            
            # Distance to Bollinger Bands
            bb_upper = f"bb_upper{tf}"
            bb_lower = f"bb_lower{tf}"
            if bb_upper in df.columns and bb_lower in df.columns:
                new_df[f"dist_{bb_upper}"] = (df[close_col] - df[bb_upper]) / (df[bb_upper] + 1e-8)
                new_df[f"dist_{bb_lower}"] = (df[close_col] - df[bb_lower]) / (df[bb_lower] + 1e-8)
                
            # Distance to VWAP
            vwap_col = f"vwap{tf}"
            if vwap_col in df.columns:
                new_df[f"dist_{vwap_col}"] = (df[close_col] - df[vwap_col]) / (df[vwap_col] + 1e-8)

    # We do NOT drop the raw columns yet! We let Mutual Information decide 
    # if the new stationary feature is mathematically better than the raw feature.
    return new_df

def process_symbol(symbol):
    print(f"\n{'='*50}\n🚀 PROCESSING SYMBOL: {symbol}\n{'='*50}")
    
    data_path = f"data/{symbol}/{TIMEFRAME}/labeled.parquet"
    if not os.path.exists(data_path):
        print(f"❌ File not found: {data_path}. Skipping.")
        return
        
    print(f"Loading {data_path}...")
    df = pd.read_parquet(data_path)
    
    # 1. Apply expert transformations
    df = engineer_stationary_features(df)
    
    # Identify feature columns
    drop_cols = ["target", "target_3class", "target_binary", "future_return", 
                 "tp_price", "sl_price", "tp_hit", "sl_hit", "hit_both", 
                 "target_hit", "stop_hit", "tp_return", "sl_return", "ehp", 
                 "reward", "pnl", "meta_action", "tp", "sl", "conf_score", "timestamp"]
    pad_cols = [c for c in df.columns if str(c).startswith("pad_")]
    
    # Hardcoded stubs with no real data source — exclude to avoid wasting elite slots
    KNOWN_STUBS = {
        "iv_btc_atm_1w", "iv_rv_spread_btc", "put_call_ratio_btc",
        "exchange_netflow_btc", "sopr_btc", "whale_transaction_count_24h",
    }
    
    features = [c for c in df.columns if c not in drop_cols and c not in pad_cols and c not in KNOWN_STUBS]
    
    # Use a large, recent contiguous block for robust MI/Correlation (100k rows = ~3 years)
    sample_size = min(100000, len(df))
    X_raw = df[features].iloc[-sample_size:]
    
    # One-time NaN guard before any fillna happens
    RAW_NAN_THRESHOLD = 0.05
    for col in features:
        raw_nan_frac = X_raw[col].isna().mean()
        if raw_nan_frac > RAW_NAN_THRESHOLD:
            print(f"⚠️ {col}: {raw_nan_frac:.1%} NaN pre-fill — verify coverage before trusting its MI")
            
    X_full = X_raw.fillna(0)
    y_full = df["target"].iloc[-sample_size:].astype(int)
    
    print(f"   -> Dataset shape for evaluation: {X_full.shape}")
    
    # 2. Calculate Mutual Information (Target Non-linear predictive power)
    print("   -> Calculating Directional Mutual Information with subsampling and stability checks...")
    
    # Subsample to avoid inflation from overlapping triple-barrier labels (e.g., every 8th row)
    SUBSAMPLE_STEP = 8
    X_sub = X_full.iloc[::SUBSAMPLE_STEP]
    y_sub = y_full.iloc[::SUBSAMPLE_STEP]
    
    # Chronological chunking for stability check
    NUM_CHUNKS = 4
    chunk_size = len(X_sub) // NUM_CHUNKS
    
    mi_scores_up_chunks = []
    mi_scores_down_chunks = []
    
    for i in range(NUM_CHUNKS):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < NUM_CHUNKS - 1 else len(X_sub)
        X_chunk = X_sub.iloc[start_idx:end_idx]
        y_chunk = y_sub.iloc[start_idx:end_idx]
        
        mi_up = mutual_info_classif(X_chunk, (y_chunk == 2).astype(int), random_state=42)
        mi_down = mutual_info_classif(X_chunk, (y_chunk == 0).astype(int), random_state=42)
        
        mi_scores_up_chunks.append(mi_up)
        mi_scores_down_chunks.append(mi_down)
        
    # Average MI across chunks to ensure stability (feature must be good across regimes)
    avg_mi_up = np.mean(mi_scores_up_chunks, axis=0)
    avg_mi_down = np.mean(mi_scores_down_chunks, axis=0)
    
    # Max of up/down MI to capture directional asymmetric edge
    mi_scores = np.maximum(avg_mi_up, avg_mi_down)
    mi_series = pd.Series(mi_scores, index=features).sort_values(ascending=False)
    
    # 3. Collinearity Clustering (On full sample for stable correlation)
    print(f"   -> Calculating Hierarchical Spearman Clusters (Threshold: {CORR_THRESHOLD})...")
    corr_matrix = spearmanr(X_full).correlation
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    corr_matrix = (corr_matrix + corr_matrix.T) / 2
    np.fill_diagonal(corr_matrix, 1)
    
    distance_matrix = 1 - np.abs(corr_matrix)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2
    np.fill_diagonal(distance_matrix, 0)
    distance_matrix = np.clip(distance_matrix, 0, 1)
    
    dist_linkage = hierarchy.ward(squareform(distance_matrix, checks=False))
    
    # Distance threshold: 1 - 0.85 correlation = 0.15 distance
    cluster_ids = hierarchy.fcluster(dist_linkage, 1 - CORR_THRESHOLD, criterion='distance')
    
    cluster_dict = {}
    for i, feat_name in enumerate(features):
        c_id = cluster_ids[i]
        if c_id not in cluster_dict:
            cluster_dict[c_id] = []
        cluster_dict[c_id].append(feat_name)
        
    # 4. De-duplicate features
    print("   -> Pruning redundant features (Keeping Highest MI per cluster)...")
    elite_features = []
    dropped_redundant = 0
    
    for c_id, feat_list in cluster_dict.items():
        if len(feat_list) == 1:
            elite_features.append(feat_list[0])
        else:
            # Sort the cluster by MI score
            sorted_feats = sorted(feat_list, key=lambda x: mi_series[x], reverse=True)
            elite_features.append(sorted_feats[0]) # Keep the single best one
            dropped_redundant += (len(feat_list) - 1)
            
    print(f"      Dropped {dropped_redundant} highly correlated redundant features.")
    
    # 5. Quota-based Feature Family Selection
    print("   -> Selecting Top Features based on Family Quotas...")
    CROSS_ASSET_SYMS = ("ETHUSDT","SOLUSDT","AVAXUSDT","BNBUSDT","DOGEUSDT")
    ORDERFLOW_COLS = {"price_diff","tick_direction","signed_volume","order_flow_imbalance",
                      "trade_direction_momentum","bid_ask_imbalance_proxy"}
    MACRO_ONCHAIN_COLS = {"vix_value","dxy_value","fear_greed_score","sopr_btc",
                           "whale_transaction_count_24h","btc_dominance","iv_btc_atm_1w",
                           "iv_rv_spread_btc","put_call_ratio_btc","exchange_netflow_btc"}
    LATENT_COLS = {"latent_pc_1","latent_pc_2","latent_pc_3","latent_pc_4","latent_pc_5","latent_regime"}
    FUNDING_OI_LIQ_KWS = ["funding_rate","cumulative_funding","open_interest","oi_change","oi_zscore","liquidation","long_short"]
    
    families = {
        "funding_oi_liq": [c for c in elite_features if any(k in c for k in FUNDING_OI_LIQ_KWS)],
        "orderflow": [c for c in elite_features if c in ORDERFLOW_COLS],
        "cross_asset": [c for c in elite_features if c.endswith(CROSS_ASSET_SYMS)],
        "macro_onchain": [c for c in elite_features if c in MACRO_ONCHAIN_COLS],
        "latent": [c for c in elite_features if c in LATENT_COLS],
    }
    assigned = set().union(*families.values())
    families["ta_multitf"] = [c for c in elite_features if c not in assigned]
    
    MIN_SLOTS = {"funding_oi_liq": 5, "orderflow": 5, "cross_asset": 6, "macro_onchain": 4, "latent": 3, "ta_multitf": 0}
    
    final_features_list = []
    
    # Fulfill quotas first
    for fam, fam_feats in families.items():
        fam_sorted = sorted(fam_feats, key=lambda x: mi_series[x], reverse=True)
        quota = min(MIN_SLOTS.get(fam, 0), len(fam_sorted))
        final_features_list.extend(fam_sorted[:quota])
        
    # Fill remaining slots up to MAX_FEATURES globally
    remaining_elite = [f for f in elite_features if f not in final_features_list]
    remaining_sorted = sorted(remaining_elite, key=lambda x: mi_series[x], reverse=True)
    
    slots_left = MAX_FEATURES - len(final_features_list)
    if slots_left > 0:
        final_features_list.extend(remaining_sorted[:slots_left])
        
    # Sort final features list by MI for display
    final_features_list = sorted(final_features_list, key=lambda x: mi_series[x], reverse=True)
    final_features_df = mi_series[final_features_list]
    
    print(f"   -> Selected Top {len(final_features_list)} Elite Features for {symbol}")
    print(final_features_df.head(10).to_string())
    
    # 6. Save Elite Dataset and Config
    # Create the final dataframe with only metadata + elite features
    meta_cols = [c for c in df.columns if c in drop_cols or c in pad_cols or c == "timestamp"]
    final_df = df[meta_cols + final_features_list]
    
    out_parquet = f"data/{symbol}/{TIMEFRAME}/labeled_elite.parquet"
    out_json = f"data/{symbol}/{TIMEFRAME}/elite_features.json"
    
    final_df.to_parquet(out_parquet, index=False)
    with open(out_json, "w") as f:
        json.dump({"elite_features": final_features_list}, f, indent=4)
        
    print(f"✅ Saved Elite Dataset -> {out_parquet} ({final_df.shape[1]} columns)")
    print(f"✅ Saved Elite Feature List -> {out_json}")

if __name__ == "__main__":
    for sym in SYMBOLS:
        try:
            process_symbol(sym)
        except Exception as e:
            print(f"⚠️ Failed processing {sym}: {e}")
