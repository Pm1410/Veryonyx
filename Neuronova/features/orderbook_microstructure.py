import pandas as pd
import numpy as np


def extract_orderbook_features(orderbook_df: pd.DataFrame, depth: int = 10) -> pd.DataFrame:
    """
    Extracts detailed orderbook microstructure features from L2 snapshots.

    Parameters:
    - orderbook_df: DataFrame with ['timestamp', 'bids', 'asks'] columns.
      Each 'bids' / 'asks' should be a list of (price, volume) tuples.
    - depth: Number of price levels to consider from top of book.

    Returns:
    - DataFrame with timestamp index and extracted features.
    """

    timestamps, bids_list, asks_list, feature_rows = [], [], [], []

    # === High-Speed Iteration ===
    for row in orderbook_df.itertuples():
        try:
            ts = pd.to_datetime(row.timestamp)
            bids = row.bids[:depth] if isinstance(row.bids, list) else []
            asks = row.asks[:depth] if isinstance(row.asks, list) else []

            bid_prices, bid_sizes = zip(*bids) if bids else ([0.0], [0.0])
            ask_prices, ask_sizes = zip(*asks) if asks else ([0.0], [0.0])

            bid_prices = np.array(bid_prices, dtype=np.float32)
            ask_prices = np.array(ask_prices, dtype=np.float32)
            bid_sizes = np.array(bid_sizes, dtype=np.float32)
            ask_sizes = np.array(ask_sizes, dtype=np.float32)

            # === Price/Spread Basics ===
            best_bid = bid_prices[0]
            best_ask = ask_prices[0]
            spread = best_ask - best_bid
            mid_price = (best_ask + best_bid) / 2

            # === Volume & Imbalance ===
            total_bid_volume = bid_sizes.sum()
            total_ask_volume = ask_sizes.sum()
            imbalance = (total_bid_volume - total_ask_volume) / (total_bid_volume + total_ask_volume + 1e-9)

            # === Top Levels Coverage ===
            top3_bid_volume = bid_sizes[:3].sum()
            top3_ask_volume = ask_sizes[:3].sum()
            top3_bid_pct = top3_bid_volume / (total_bid_volume + 1e-9)
            top3_ask_pct = top3_ask_volume / (total_ask_volume + 1e-9)

            # === Depth Shape Features ===
            bid_concentration = np.std(bid_sizes)
            ask_concentration = np.std(ask_sizes)
            bid_skewness = (bid_sizes[:depth // 2].sum() - bid_sizes[depth // 2:].sum()) / (total_bid_volume + 1e-9)
            ask_skewness = (ask_sizes[:depth // 2].sum() - ask_sizes[depth // 2:].sum()) / (total_ask_volume + 1e-9)

            # === Liquidity Slope ===
            bid_liquidity_slope = np.polyfit(np.arange(1, len(bid_sizes)+1), bid_sizes, 1)[0] if len(bid_sizes) > 1 else 0
            ask_liquidity_slope = np.polyfit(np.arange(1, len(ask_sizes)+1), ask_sizes, 1)[0] if len(ask_sizes) > 1 else 0

            feature_rows.append({
                "timestamp": ts,
                "spread_proxy": spread,
                "mid_price": mid_price,
                "volume_imbalance": imbalance,
                "top3_vs_total_bid": top3_bid_pct,
                "top3_vs_total_ask": top3_ask_pct,
                "depth_concentration_bid": bid_concentration,
                "depth_concentration_ask": ask_concentration,
                "bid_skewness": bid_skewness,
                "ask_skewness": ask_skewness,
                "bid_liquidity_slope": bid_liquidity_slope,
                "ask_liquidity_slope": ask_liquidity_slope
            })

        except Exception as e:
            print(f"[⚠️] Skipping malformed row at index {row.Index}: {e}")

    features_df = pd.DataFrame(feature_rows)

    if not features_df.empty:
        features_df["imbalance_momentum"] = features_df["volume_imbalance"].diff().fillna(0)
        return features_df.set_index("timestamp").sort_index()
    else:
        return pd.DataFrame(columns=[
            "spread_proxy", "mid_price", "volume_imbalance", "top3_vs_total_bid", "top3_vs_total_ask",
            "depth_concentration_bid", "depth_concentration_ask", "bid_skewness", "ask_skewness",
            "bid_liquidity_slope", "ask_liquidity_slope", "imbalance_momentum"
        ])
