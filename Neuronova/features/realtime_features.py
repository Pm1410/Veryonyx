import numpy as np
import pandas as pd
from collections import deque
import time


class RealTimeFeatureExtractor:
    """
    Extracts real-time orderbook and trade-based microstructure features,
    including whale detection, bullrush signals, and volatility-aware regimes.
    """

    def __init__(self, maxlen=300):
        self.orderbook_snapshots = deque(maxlen=maxlen)
        self.trade_ticks = deque(maxlen=maxlen)

    def extract_features_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies lightweight transformation on historical DataFrame:
        Adds tick_direction, signed volume, OFI, trade momentum, etc.
        """
        df = df.copy()
        df["price_diff"] = df["close"].diff()
        df["tick_direction"] = np.sign(df["price_diff"]).fillna(0)
        df["signed_volume"] = df["volume"] * df["tick_direction"]
        df["order_flow_imbalance"] = df["signed_volume"].rolling(10).sum()
        df["trade_direction_momentum"] = df["tick_direction"].rolling(10).mean()
        return df

    def update_orderbook(self, bids, asks):
        """
        Accepts top bid/ask lists and appends orderbook snapshot to memory.
        """
        min_len = min(len(bids), len(asks), 10)
        bids = sorted(bids, key=lambda x: -x[0])[:min_len]
        asks = sorted(asks, key=lambda x: x[0])[:min_len]
        if not bids or not asks:
            return

        bid_prices, bid_vols = zip(*bids) if bids else ([0], [0])
        ask_prices, ask_vols = zip(*asks) if asks else ([0], [0])

        bid_prices, bid_vols = np.array(bid_prices), np.array(bid_vols)
        ask_prices, ask_vols = np.array(ask_prices), np.array(ask_vols)

        best_bid, best_ask = bid_prices[0], ask_prices[0]
        mid_price = (best_bid + best_ask) / 2
        spread = best_ask - best_bid

        bid_volume = bid_vols[:5].sum()
        ask_volume = ask_vols[:5].sum()
        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-9)
        depth_ratio = bid_volume / (ask_volume + 1e-9)
        depth_skew = (bid_vols.sum() - ask_vols.sum()) / (bid_vols.sum() + ask_vols.sum() + 1e-9)

        bid_vwap = np.sum(bid_prices * bid_vols) / (bid_vols.sum() + 1e-9)
        ask_vwap = np.sum(ask_prices * ask_vols) / (ask_vols.sum() + 1e-9)

        bid_slope = np.polyfit(range(len(bid_prices)), bid_prices[::-1], 1)[0] if len(bid_prices) > 1 else 0.0
        ask_slope = np.polyfit(range(len(ask_prices)), ask_prices, 1)[0] if len(ask_prices) > 1 else 0.0

        self.orderbook_snapshots.append({
            'timestamp': time.time(),
            'mid_price': mid_price,
            'spread': spread,
            'orderbook_imbalance': imbalance,
            'depth_ratio': depth_ratio,
            'cumulative_depth_skew': depth_skew,
            'bid_vwap': bid_vwap,
            'ask_vwap': ask_vwap,
            'bid_slope': bid_slope,
            'ask_slope': ask_slope,
        })

    def update_trade(self, price, volume, side):
        """
        Appends a trade tick to memory with price, volume, and side ('Buy'/'Sell').
        """
        self.trade_ticks.append({
            'timestamp': time.time(),
            'price': price,
            'volume': volume,
            'side': side
        })

    def extract_features(self):
        """
        Combines all collected snapshots and ticks into a single real-time feature vector.
        Returns a dictionary of features or None if not enough data.
        """
        if len(self.orderbook_snapshots) < 10 or len(self.trade_ticks) < 10:
            return None

        ob_df = pd.DataFrame(self.orderbook_snapshots).set_index("timestamp")
        ob_df["mid_return"] = ob_df["mid_price"].pct_change()
        ob_df["volatility"] = ob_df["mid_return"].rolling(window=5).std()

        # === Orderbook Features ===
        ob_features = {
            "spread": ob_df["spread"].iloc[-1],
            "orderbook_imbalance": ob_df["orderbook_imbalance"].iloc[-1],
            "depth_ratio": ob_df["depth_ratio"].iloc[-1],
            "cumulative_depth_skew": ob_df["cumulative_depth_skew"].iloc[-1],
            "mid_price_volatility": ob_df["volatility"].iloc[-1],
            "bid_vwap": ob_df["bid_vwap"].iloc[-1],
            "ask_vwap": ob_df["ask_vwap"].iloc[-1],
            "bid_slope": ob_df["bid_slope"].iloc[-1],
            "ask_slope": ob_df["ask_slope"].iloc[-1],
        }

        tr_df = pd.DataFrame(self.trade_ticks).set_index("timestamp")
        tr_df["price_diff"] = tr_df["price"].diff()
        tr_df["tick_direction"] = np.sign(tr_df["price_diff"]).fillna(0)
        tr_df["signed_volume"] = tr_df["volume"] * tr_df["tick_direction"]

        buy_vol = tr_df[tr_df["side"] == "Buy"]["volume"].sum()
        sell_vol = tr_df[tr_df["side"] == "Sell"]["volume"].sum()
        buy_count = (tr_df["side"] == "Buy").sum()
        sell_count = (tr_df["side"] == "Sell").sum()

        # === Whale Detection ===
        large_trade_thresh = tr_df["volume"].rolling(50).quantile(0.9).iloc[-1]
        recent_large_trades = tr_df[tr_df["volume"] > large_trade_thresh]
        whale_buy = int((recent_large_trades["side"] == "Buy").sum() > 1)
        whale_sell = int((recent_large_trades["side"] == "Sell").sum() > 1)
        whale_imbalance = int(abs(ob_features["orderbook_imbalance"]) > 0.8)

        whale_features = {
            "whale_buy_signal": whale_buy,
            "whale_sell_signal": whale_sell,
            "whale_orderbook_signal": whale_imbalance
        }

        # === Bull Rush Detector ===
        bull_momentum = tr_df["tick_direction"].rolling(20).sum().iloc[-1]
        bull_volatility = ob_df["volatility"].iloc[-1]
        bull_buy_pressure = buy_vol / (buy_vol + sell_vol + 1e-9)
        bullrush_score = (bull_momentum * bull_buy_pressure) / (bull_volatility + 1e-6)
        macro_regime = 1 if bullrush_score > 5 else -1 if bullrush_score < -5 else 0

        bullrush_features = {
            "bullrush_score": bullrush_score,
            "macro_regime": macro_regime
        }

        # === Trade-Based Features ===
        trade_features = {
            "last_price_change": tr_df["price_diff"].iloc[-1],
            "tick_direction": tr_df["tick_direction"].iloc[-1],
            "trade_volume_skew": (buy_vol - sell_vol) / (buy_vol + sell_vol + 1e-9),
            "tick_count_imbalance": buy_count - sell_count,
            "avg_trade_size": tr_df["volume"].mean(),
            "buy_volume_pct": buy_vol / (buy_vol + sell_vol + 1e-9),
            "sell_volume_pct": sell_vol / (buy_vol + sell_vol + 1e-9),
            "order_flow_imbalance": tr_df["signed_volume"].rolling(10).sum().iloc[-1],
            "trade_direction_momentum": tr_df["tick_direction"].rolling(10).mean().iloc[-1],
        }

        return {**ob_features, **trade_features, **whale_features, **bullrush_features}


# === Quick Test
if __name__ == "__main__":
    extractor = RealTimeFeatureExtractor()
    for _ in range(300):
        extractor.update_orderbook(
            bids=[(100 - i * 0.1, 1 + i * np.random.rand() * 10) for i in range(10)],
            asks=[(100 + i * 0.1, 1 + i * np.random.rand() * 10) for i in range(10)]
        )
        extractor.update_trade(
            price=100 + np.random.randn() * 0.1,
            volume=np.random.rand() * 10,
            side='Buy' if np.random.rand() > 0.5 else 'Sell'
        )
    features = extractor.extract_features()
    print("\n✅ Neuronova Real-Time Feature Vector:")
    print(pd.Series(features).round(5))
