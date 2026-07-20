# === build_all_features.py ===

import pandas as pd
import numpy as np
import os
import sys

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NEURONOVA_DIR = os.path.join(PROJECT_ROOT, "Neuronova")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if NEURONOVA_DIR not in sys.path:
    sys.path.insert(0, NEURONOVA_DIR)

from features.indicators import add_technical_indicators
from features.realtime_features import RealTimeFeatureExtractor
from features.orderbook_microstructure import extract_orderbook_features
from features.volatility_regime_detector import detect_volatility_regime
from features.latent_regime_encoder import train_and_save_regime_model
from features.generate_232_mtf_features import generate_232_mtf

def add_cross_symbol_features(df, symbol, save_root="data"):
    df = df.copy()
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
    other_symbols = [s for s in symbols if s != symbol]
    
    # Calculate ret_current
    if "log_return" in df.columns:
        df["ret_current"] = df["log_return"]
    elif "close" in df.columns:
        df["ret_current"] = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    else:
        df["ret_current"] = 0.0

    for other in other_symbols:
        other_path = os.path.join(save_root, other, "15m", "raw.parquet")
        if os.path.exists(other_path):
            try:
                print(f"🔗 Computing cross-symbol features with {other}...")
                other_df = pd.read_parquet(other_path)[["timestamp", "close"]].rename(columns={"close": f"close_{other}"})
                other_df["timestamp"] = pd.to_datetime(other_df["timestamp"])
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = pd.merge_asof(
                    df.sort_values("timestamp"),
                    other_df.sort_values("timestamp"),
                    on="timestamp",
                    direction="backward"
                )
                close_col = f"close_{other}"
                ret_col = f"ret_{other}"
                df[ret_col] = np.log(df[close_col] / df[close_col].shift(1)).fillna(0.0)
                
                # Spread feature
                df[f"spread_{other}"] = df["ret_current"] - df[ret_col]
                
                # Lead-lag return
                df[f"lag_ret_{other}"] = df[ret_col].shift(1).fillna(0.0)
                
                # Rolling correlations
                df[f"corr_10_{other}"] = df["ret_current"].rolling(10).corr(df[ret_col]).fillna(0.0)
                df[f"corr_50_{other}"] = df["ret_current"].rolling(50).corr(df[ret_col]).fillna(0.0)
                
                df.drop(columns=[close_col], inplace=True)
            except Exception as e:
                print(f"[⚠] Cross-symbol error for {other}: {e}")
                
    if "ret_current" in df.columns:
        df.drop(columns=["ret_current"], inplace=True)
    return df

def build_all_features(
    df: pd.DataFrame,
    orderbook_df: pd.DataFrame = None,
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
    macro_data: pd.DataFrame = None,
    save_root: str = "data",
    fit_regime: bool = False
) -> pd.DataFrame:

    if df.empty:
        raise ValueError(f"[✘] OHLCV data is empty for {symbol} {timeframe}")

    df = df.copy()
    df["symbol"] = symbol
    df["timeframe"] = timeframe
    
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # === [1] Generate technical indicators for all timeframes ===
    # This step ensures that lower/higher TF indicators are available for MTF features
    all_tfs = ["15m", "1h", "4h", "1d"]
    for tf in all_tfs:
        tf_path = os.path.join(save_root, symbol, tf, "raw.parquet")
        if not os.path.exists(tf_path):
            print(f"[⚠️] Skipping TF {tf} — raw file not found at {tf_path}")
            continue
        try:
            tf_df = pd.read_parquet(tf_path)
            add_technical_indicators(tf_df, symbol=symbol, interval=tf, save=True, root=save_root)
        except Exception as e:
            print(f"[⚠️] Failed to compute/save indicators for {symbol}-{tf}: {e}")

    # === [2] Generate 232-D MTF feature matrix ===
    try:
        print(f"🧬 Generating 232-MTF matrix for {symbol}...")
        df = generate_232_mtf(symbol=symbol, base_tf=timeframe, root=save_root)
    except Exception as e:
        print(f"[⚠] 232-MTF generation error: {e}")
        # If MTF fails, we still have the base indicators from step 1
        pass

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # === [2.5] Custom Microstructure & Interaction Features ===
    try:
        print(f"🔬 Computing Microstructure & Interaction features for {symbol}...")
        df["wick_ratio"] = (df["high"] - df["low"]) / df["close"]
        df["body_ratio"] = abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-8)
        
        if "taker_buy_base_asset_volume" in df.columns and "volume" in df.columns:
            df["buy_volume_ratio"] = df["taker_buy_base_asset_volume"] / (df["volume"] + 1e-8)
        elif "buy_volume" in df.columns and "volume" in df.columns:
            df["buy_volume_ratio"] = df["buy_volume"] / (df["volume"] + 1e-8)
            
        ret = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
        vol_20 = ret.rolling(20).std()
        vol_200 = ret.rolling(200).std()
        df["rolling_volatility_rank"] = (vol_20 / (vol_200 + 1e-8)).fillna(0.0)
        
        # Interactions
        if "adx_1d" in df.columns and "bb_width_1d" in df.columns:
            df["adx_x_bbwidth"] = df["adx_1d"] * df["bb_width_1d"]
            
        if "volume_1d" in df.columns and "lag_return_1_1d" in df.columns:
            df["volume_x_momentum"] = df["volume_1d"] * df["lag_return_1_1d"]
            
    except Exception as e:
        print(f"[⚠] Custom Microstructure error: {e}")

    # === [3] Funding Rate Integration ===
    funding_path = os.path.join(save_root, symbol, "funding", "funding_history.parquet")
    if os.path.exists(funding_path):
        try:
            print(f"💸 Integrating funding rates for {symbol}...")
            funding_df = pd.read_parquet(funding_path)
            funding_df["timestamp"] = pd.to_datetime(funding_df["timestamp"])
            if "datetime" in funding_df.columns:
                funding_df.drop(columns=["datetime"], inplace=True)
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                funding_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
            if "funding_rate" in df.columns:
                raw_nan_frac = df["funding_rate"].isna().mean()
                if raw_nan_frac > 0.05:
                    print(f"⚠️ funding_rate: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                df["funding_rate"] = df["funding_rate"].ffill().fillna(0.0)
                
                # Dynamic timeframe calculation
                tf_mins = 15
                if timeframe.endswith('m'): tf_mins = int(timeframe[:-1])
                elif timeframe.endswith('h'): tf_mins = int(timeframe[:-1]) * 60
                elif timeframe.endswith('d'): tf_mins = int(timeframe[:-1]) * 1440
                c_8h = max(1, int(480 / tf_mins))
                c_24h = max(1, int(1440 / tf_mins))
                c_72h = max(1, int(4320 / tf_mins))
                
                # --- NEW TIER 1 FUNDING FEATURES ---
                df['funding_rate_rolling_mean_8h'] = df['funding_rate'].rolling(c_8h).mean().bfill()
                df['funding_rate_rolling_std_8h'] = df['funding_rate'].rolling(c_8h).std().bfill().fillna(1e-8)
                df['funding_rate_rolling_mean_24h'] = df['funding_rate'].rolling(c_24h).mean().bfill()
                df['funding_rate_rolling_std_24h'] = df['funding_rate'].rolling(c_24h).std().bfill().fillna(1e-8)
                df['funding_rate_zscore_24h'] = (df['funding_rate'] - df['funding_rate_rolling_mean_24h']) / (df['funding_rate_rolling_std_24h'] + 1e-8)
                df['funding_rate_zscore_72h'] = (df['funding_rate'] - df['funding_rate'].rolling(c_72h).mean().bfill()) / (df['funding_rate'].rolling(c_72h).std().bfill().fillna(1e-8) + 1e-8)
                df['cumulative_funding_24h'] = df['funding_rate'].rolling(c_24h).sum().bfill()

        except Exception as e:
            print(f"[⚠] Funding rate merge error: {e}")

    # === [3.5] Open Interest & L/S Metrics Integration ===
    metrics_path = os.path.join(save_root, symbol, "metrics", "metrics.parquet")
    if os.path.exists(metrics_path):
        try:
            print(f"📊 Integrating Open Interest & Metrics for {symbol}...")
            metrics_df = pd.read_parquet(metrics_path)
            metrics_df["timestamp"] = pd.to_datetime(metrics_df["timestamp"])
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                metrics_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
            # Forward fill the metrics (like open interest, long_short_ratio) and fill remaining NaNs
            for col in metrics_df.columns:
                if col != "timestamp" and col in df.columns:
                    raw_nan_frac = df[col].isna().mean()
                    if raw_nan_frac > 0.05:
                        print(f"⚠️ {col}: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                    df[col] = df[col].ffill().bfill().fillna(0.0)
                    
            # --- NEW TIER 1 OI FEATURES ---
            tf_mins = 15
            if timeframe.endswith('m'): tf_mins = int(timeframe[:-1])
            elif timeframe.endswith('h'): tf_mins = int(timeframe[:-1]) * 60
            elif timeframe.endswith('d'): tf_mins = int(timeframe[:-1]) * 1440
            c_24h = max(1, int(1440 / tf_mins))
            c_1h = max(1, int(60 / tf_mins))
            c_4h = max(1, int(240 / tf_mins))
            
            if "sum_open_interest_value" in df.columns:
                df['oi_change_1h'] = df['sum_open_interest_value'].pct_change(c_1h).replace([np.inf, -np.inf], 0.0).fillna(0.0)
                df['oi_change_4h'] = df['sum_open_interest_value'].pct_change(c_4h).replace([np.inf, -np.inf], 0.0).fillna(0.0)
                df['oi_zscore_24h'] = (df['sum_open_interest_value'] - df['sum_open_interest_value'].rolling(c_24h).mean().bfill()) / (df['sum_open_interest_value'].rolling(c_24h).std().bfill().fillna(1e-8) + 1e-8)
                
                # --- SYNTHETIC LIQUIDATIONS (Tier 1 Proxy) ---
                # Real liquidations occur when Open Interest drops sharply amid high volume and a directional price move
                oi_drop = df['sum_open_interest_value'].diff().clip(upper=0).abs().fillna(0.0)
                price_dir = df['close'] - df['open']
                vol_spike = df['volume'] / (df['volume'].rolling(c_24h).mean().fillna(1e-8) + 1e-8)
                
                df['liquidation_long_raw'] = np.where(price_dir < 0, oi_drop * vol_spike, 0.0)
                df['liquidation_short_raw'] = np.where(price_dir > 0, oi_drop * vol_spike, 0.0)
                
                df['liquidation_long_1h'] = df['liquidation_long_raw'].rolling(c_1h).sum().bfill()
                df['liquidation_short_1h'] = df['liquidation_short_raw'].rolling(c_1h).sum().bfill()
                df['liquidation_long_4h'] = df['liquidation_long_raw'].rolling(c_4h).sum().bfill()
                df['liquidation_short_4h'] = df['liquidation_short_raw'].rolling(c_4h).sum().bfill()
                df['liquidation_ratio_1h'] = df['liquidation_long_1h'] / (df['liquidation_short_1h'] + 1e-8)
                
                df.drop(columns=['liquidation_long_raw', 'liquidation_short_raw'], inplace=True)
                
        except Exception as e:
            print(f"[⚠] Metrics merge error: {e}")

    # === [3.8] BTC Market-Wide Cross-Features (Tier 2) ===
    if symbol != "BTCUSDT":
        try:
            print(f"🔗 Pulling BTC macro features for {symbol}...")
            # 1. BTC Funding Rate
            btc_funding = os.path.join(save_root, "BTCUSDT", "funding", "funding_history.parquet")
            if os.path.exists(btc_funding):
                b_fund = pd.read_parquet(btc_funding)[['timestamp', 'funding_rate']].rename(columns={'funding_rate': 'btc_funding_rate'})
                b_fund['timestamp'] = pd.to_datetime(b_fund['timestamp'])
                df = pd.merge_asof(df.sort_values("timestamp"), b_fund.sort_values("timestamp"), on="timestamp", direction="backward")
                raw_nan_frac = df['btc_funding_rate'].isna().mean()
                if raw_nan_frac > 0.05:
                    print(f"⚠️ btc_funding_rate: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                df['btc_funding_rate'] = df['btc_funding_rate'].ffill().fillna(0.0)
                
            # 2. BTC Open Interest Z-Score & Liq Ratio
            btc_metrics = os.path.join(save_root, "BTCUSDT", "metrics", "metrics.parquet")
            if os.path.exists(btc_metrics):
                b_met = pd.read_parquet(btc_metrics)[['timestamp', 'sum_open_interest_value']].rename(columns={'sum_open_interest_value': 'btc_oi'})
                b_met['timestamp'] = pd.to_datetime(b_met['timestamp'])
                df = pd.merge_asof(df.sort_values("timestamp"), b_met.sort_values("timestamp"), on="timestamp", direction="backward")
                raw_nan_frac = df['btc_oi'].isna().mean()
                if raw_nan_frac > 0.05:
                    print(f"⚠️ btc_oi: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                df['btc_oi'] = df['btc_oi'].ffill().fillna(0.0)
                df['btc_oi_zscore_24h'] = (df['btc_oi'] - df['btc_oi'].rolling(c_24h).mean().bfill()) / (df['btc_oi'].rolling(c_24h).std().bfill().fillna(1e-8) + 1e-8)
                
                # BTC Liq ratio proxy
                b_oi_drop = df['btc_oi'].diff().clip(upper=0).abs().fillna(0.0)
                df['btc_liquidation_ratio_1h'] = np.where(df['close'] - df['open'] < 0, b_oi_drop, 0.0).cumsum() / (np.where(df['close'] - df['open'] > 0, b_oi_drop, 0.0).cumsum() + 1e-8)
                df.drop(columns=['btc_oi'], inplace=True)
                
        except Exception as e:
            print(f"[⚠] BTC cross-features merge error: {e}")

    # === [4] Top-Level Orderbook & Whale Proxies (Tier 3) ===
    try:
        print(f"🐋 Computing Orderbook & Whale proxies for {symbol}...")
        # Large Order Ratio proxy: (taker volume / total volume) deviations
        if "taker_buy_base_asset_volume" in df.columns:
            taker_ratio = df["taker_buy_base_asset_volume"] / (df["volume"] + 1e-8)
            df['large_order_ratio'] = taker_ratio / (taker_ratio.rolling(c_24h).mean() + 1e-8)
            
        # Bid-Ask Imbalance L5 proxy: We don't have L5 orderbook here, but we can proxy it via high/low volume spreads
        # The true bid_ask_imbalance_l5 requires real orderbook data, but we can insert an engineered proxy:
        buying_pressure = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8) * df['volume']
        selling_pressure = (df['high'] - df['close']) / (df['high'] - df['low'] + 1e-8) * df['volume']
        df['bid_ask_imbalance_proxy'] = (buying_pressure - selling_pressure) / (df['volume'] + 1e-8)
        
        # IV/RV Spread and Put/Call ratio require Deribit options data. We set up empty columns to maintain shape 
        # until the user wires in an options API key.
        for stub_col in ['iv_btc_atm_1w', 'iv_rv_spread_btc', 'put_call_ratio_btc', 'exchange_netflow_btc', 'sopr_btc', 'whale_transaction_count_24h']:
            if stub_col not in df.columns or df[stub_col].isna().mean() == 1.0:
                print(f"⚠️ {stub_col}: 100.0% NaN (Missing completely) before fill — check history coverage")
        
        df['iv_btc_atm_1w'] = df.get('iv_btc_atm_1w', 0.0)
        df['iv_rv_spread_btc'] = df.get('iv_rv_spread_btc', 0.0)
        df['put_call_ratio_btc'] = df.get('put_call_ratio_btc', 1.0)
        df['exchange_netflow_btc'] = df.get('exchange_netflow_btc', 0.0)
        df['sopr_btc'] = df.get('sopr_btc', 1.0)
        df['whale_transaction_count_24h'] = df.get('whale_transaction_count_24h', 0.0)
        
        # Fill existing ones just in case they were partially merged earlier
        df['iv_btc_atm_1w'] = df['iv_btc_atm_1w'].fillna(0.0)
        df['iv_rv_spread_btc'] = df['iv_rv_spread_btc'].fillna(0.0)
        df['put_call_ratio_btc'] = df['put_call_ratio_btc'].fillna(1.0)
        df['exchange_netflow_btc'] = df['exchange_netflow_btc'].fillna(0.0)
        df['sopr_btc'] = df['sopr_btc'].fillna(1.0)
        df['whale_transaction_count_24h'] = df['whale_transaction_count_24h'].fillna(0.0)
        
    except Exception as e:
        print(f"[⚠] Whale proxy error: {e}")

    # === [4] Real-time Microstructure Features ===
    try:
        print(f"📡 Extracting realtime microstructure features...")
        if isinstance(RealTimeFeatureExtractor, type):
            extractor = RealTimeFeatureExtractor()
            df = extractor.extract_features_from_df(df)
        else:
            df = RealTimeFeatureExtractor(df)
    except Exception as e:
        print(f"[⚠] Realtime feature error: {e}")

    # === [5] Orderbook Microstructure ===
    if orderbook_df is not None and not orderbook_df.empty:
        try:
            print(f"📚 Merging orderbook features...")
            orderbook_df["timestamp"] = pd.to_datetime(orderbook_df["timestamp"])
            ob_features = extract_orderbook_features(orderbook_df.sort_values("timestamp"))
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                ob_features.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
        except Exception as e:
            print(f"[⚠] Orderbook feature error: {e}")

    # === [5.5] BTC Dominance Integration ===
    dom_path = os.path.join(save_root, "macro", "btc_dominance.csv")
    if os.path.exists(dom_path):
        try:
            print(f"👑 Integrating BTC Dominance...")
            dom_df = pd.read_csv(dom_path)
            dom_df["timestamp"] = pd.to_datetime(dom_df["timestamp"])
            dom_df["btc_dominance"] = dom_df["value"] / 1e12
            dom_df = dom_df[["timestamp", "btc_dominance"]].sort_values("timestamp")
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                dom_df,
                on="timestamp",
                direction="backward"
            )
            if "btc_dominance" in df.columns:
                raw_nan_frac = df["btc_dominance"].isna().mean()
                if raw_nan_frac > 0.05:
                    print(f"⚠️ btc_dominance: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                df["btc_dominance"] = df["btc_dominance"].ffill().bfill().fillna(0.0)
        except Exception as e:
            print(f"[⚠] BTC Dominance merge error: {e}")

    # === [5.6] Cross-Symbol Lead-Lag Features ===
    try:
        df = add_cross_symbol_features(df, symbol=symbol, save_root=save_root)
    except Exception as e:
        print(f"[⚠] Cross-symbol lead-lag features error: {e}")

    # === [6] Volatility Regime Detection ===
    try:
        print(f"📈 Detecting volatility regimes...")
        df = detect_volatility_regime(df, n_regimes=3, use_atr=True, fit_regime=fit_regime, symbol=symbol)
    except Exception as e:
        print(f"[⚠] Volatility regime error: {e}")

    # === [7] Latent Regime Encoding ===
    try:
        print(f"🧠 Encoding latent market states...")
        if fit_regime:
            df = train_and_save_regime_model(df, n_latent_features=5, n_states=3, symbol=symbol)
        else:
            from features.latent_regime_encoder import apply_saved_regime_model
            df = apply_saved_regime_model(df, n_latent_features=5, symbol=symbol)
    except Exception as e:
        print(f"[⚠] Latent state error: {e}")

    # === [8] Global Macro & Sentiment Merge ===
    try:
        print(f"🌍 Merging global macro & sentiment data...")
        macro_files = {
            "vix": os.path.join(save_root, "macro", "vix.csv"),
            "dxy": os.path.join(save_root, "macro", "dxy.csv"),
            "sentiment": os.path.join(save_root, "processed", "sentiment_scores.csv")
        }
        
        for name, file_path in macro_files.items():
            if os.path.exists(file_path):
                m_df = pd.read_csv(file_path)
                m_df["timestamp"] = pd.to_datetime(m_df["timestamp"])
                m_df.dropna(subset=["timestamp"], inplace=True)
                
                if name == "sentiment":
                    m_df = m_df[["timestamp", "score"]].rename(columns={"score": "fear_greed_score"})
                else:
                    m_df = m_df[["timestamp", "value"]].rename(columns={"value": f"{name}_value"})
                    
                df = pd.merge_asof(
                    df.sort_values("timestamp"),
                    m_df.sort_values("timestamp"),
                    on="timestamp",
                    direction="backward"
                )
                
                if name == "sentiment":
                    raw_nan_frac = df["fear_greed_score"].isna().mean()
                    if raw_nan_frac > 0.05:
                        print(f"⚠️ fear_greed_score: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                    df["fear_greed_score"] = df["fear_greed_score"].ffill().fillna(0.5) # 0.5 is neutral
                else:
                    col_name = f"{name}_value"
                    df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
                    raw_nan_frac = df[col_name].isna().mean()
                    if raw_nan_frac > 0.05:
                        print(f"⚠️ {col_name}: {raw_nan_frac:.1%} NaN before fill — check history coverage")
                    df[col_name] = df[col_name].ffill().bfill().fillna(0.0)
                    
    except Exception as e:
        print(f"[⚠] Macro/Sentiment merge error: {e}")

    # === [8.5] Advanced Regime-Agnostic Quant Features ===
    try:
        print(f"🔬 Engineering Advanced Regime-Agnostic Features for {symbol}...")
        tf_mins = 15
        if timeframe.endswith('m'): tf_mins = int(timeframe[:-1])
        elif timeframe.endswith('h'): tf_mins = int(timeframe[:-1]) * 60
        elif timeframe.endswith('d'): tf_mins = int(timeframe[:-1]) * 1440
        
        # 1. Volatility-Adjusted Momentum (Normalize Indicators by ATR)
        if "macd" in df.columns and "atr_14" in df.columns:
            df["macd_vol_adj"] = df["macd"] / (df["atr_14"] + 1e-8)
        if "macd_1h" in df.columns and "atr_14_1h" in df.columns:
            df["macd_vol_adj_1h"] = df["macd_1h"] / (df["atr_14_1h"] + 1e-8)
            
        # 2. Regime-Relative Order Flow (Macro Delta)
        # 30 days = 43200 mins
        c_30d = max(1, int(43200 / tf_mins))
        if "funding_rate" in df.columns:
            df["funding_macro_delta"] = df["funding_rate"] - df["funding_rate"].rolling(c_30d).mean().bfill()
        if "sum_open_interest_value" in df.columns:
            df["oi_macro_delta_pct"] = (df["sum_open_interest_value"] - df["sum_open_interest_value"].rolling(c_30d).mean().bfill()) / (df["sum_open_interest_value"].rolling(c_30d).mean().bfill() + 1e-8)

        # 3. Cross-Asset Trend Alignment (Beta Factor)
        if "ema_12" in df.columns and "ema_50" in df.columns:
            df["trend_local"] = np.sign(df["ema_12"] - df["ema_50"])
            
            # Fetch BTC trend if available
            btc_raw = os.path.join(save_root, "BTCUSDT", "15m", "raw.parquet")
            if symbol != "BTCUSDT" and os.path.exists(btc_raw):
                btc_df = pd.read_parquet(btc_raw)[["timestamp", "close"]]
                btc_df["timestamp"] = pd.to_datetime(btc_df["timestamp"])
                btc_df["btc_ema_12"] = btc_df["close"].ewm(span=12, adjust=False).mean()
                btc_df["btc_ema_50"] = btc_df["close"].ewm(span=50, adjust=False).mean()
                btc_df["btc_trend"] = np.sign(btc_df["btc_ema_12"] - btc_df["btc_ema_50"])
                
                df = pd.merge_asof(
                    df.sort_values("timestamp"),
                    btc_df[["timestamp", "btc_trend"]].sort_values("timestamp"),
                    on="timestamp",
                    direction="backward"
                )
                df["trend_alignment"] = df["trend_local"] * df["btc_trend"].ffill().fillna(0)
            else:
                df["trend_alignment"] = df["trend_local"]

    except Exception as e:
        print(f"[⚠] Advanced Quant Features error: {e}")

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"✅ Ultimate features built for {symbol} ({timeframe}) | Rows: {len(df)} | Final Dim: {df.shape[1]}")

    # === [9] Save Final Feature-Enriched Data ===
    final_save_path = os.path.join(save_root, symbol, timeframe, "indicators_mtf.parquet")
    df.to_parquet(final_save_path, index=False)
    print(f"💾 Saved → {final_save_path}")

    return df


if __name__ == "__main__":
    try:
        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
        tf = "15m"
        for sym in symbols:
            raw_path = os.path.join(PROJECT_ROOT, "Neuronova", "data", sym, tf, "raw.parquet")
            if not os.path.exists(raw_path):
                print(f"[❌] Missing raw.parquet for {sym} at {raw_path}")
                continue

            df = pd.read_parquet(raw_path)
            # Use fit_regime=True to fit and save the GMM models on full history
            build_all_features(df, symbol=sym, timeframe=tf, save_root=os.path.join(PROJECT_ROOT, "Neuronova", "data"), fit_regime=True)

    except Exception as e:
        print(f"❌ Failed to run feature_engineering: {e}")
