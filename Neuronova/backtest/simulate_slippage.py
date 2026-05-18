import numpy as np
import pandas as pd
import os
import json

# === Config ===
ROOT = "Neuronova"
ORDERBOOK_PATH = os.path.join(ROOT, "data", "raw", "orderbook")  # contains orderbook snapshots
DEFAULT_SLIPPAGE_BPS = 5  # basis points (0.05%) for fallback

# === Helper ===
def load_orderbook(symbol: str, timestamp: int):
    file_path = os.path.join(ORDERBOOK_PATH, f"{symbol}_{timestamp}.json")
    if not os.path.exists(file_path):
        return None
    with open(file_path, "r") as f:
        return json.load(f)

# === Core Function ===
def simulate_slippage(symbol: str, timestamp: int, side: str, quantity: float) -> float:
    """
    Simulate slippage by walking the order book depth for the given quantity.
    
    Args:
        symbol (str): e.g. 'BTCUSDT'
        timestamp (int): Unix epoch in ms
        side (str): 'buy' or 'sell'
        quantity (float): how much to buy or sell
    
    Returns:
        avg_price (float): average price after slippage
    """
    orderbook = load_orderbook(symbol, timestamp)
    if orderbook is None:
        print(f"[WARN] Orderbook not found for {symbol} at {timestamp}. Using fallback slippage.")
        market_price = orderbook_fallback_price(symbol)
        slippage_price = market_price * (1 + DEFAULT_SLIPPAGE_BPS / 10000.0 if side == "buy" else 1 - DEFAULT_SLIPPAGE_BPS / 10000.0)
        return slippage_price

    book = orderbook['bids'] if side == 'buy' else orderbook['asks']
    book = sorted(book, key=lambda x: float(x[0]), reverse=(side == 'buy'))

    total_cost, filled = 0.0, 0.0
    for price, size in book:
        price = float(price)
        size = float(size)
        take = min(size, quantity - filled)
        total_cost += take * price
        filled += take
        if filled >= quantity:
            break

    if filled < quantity:
        print(f"[WARN] Not enough depth in book for {symbol} at {timestamp}. Partial fill.")
        total_cost += (quantity - filled) * price  # assume worst price
        filled = quantity

    avg_price = total_cost / filled
    return avg_price

# === Fallback Price (used if no order book) ===
def orderbook_fallback_price(symbol: str):
    # Use latest OHLCV price or a default
    price_data = os.path.join(ROOT, "data", "processed", f"{symbol}_latest_price.csv")
    if os.path.exists(price_data):
        df = pd.read_csv(price_data)
        return df["close"].iloc[-1]
    else:
        return 10000  # arbitrary fallback

# === Batch Simulation ===
def simulate_batch_slippage(orders_df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate slippage for a batch of trades. 
    Required columns: ['symbol', 'timestamp', 'side', 'quantity']

    Returns:
        DataFrame with additional 'slippage_price' column
    """
    prices = []
    for idx, row in orders_df.iterrows():
        price = simulate_slippage(row['symbol'], row['timestamp'], row['side'], row['quantity'])
        prices.append(price)
    orders_df['slippage_price'] = prices
    return orders_df

# === Example Usage ===
if __name__ == "__main__":
    sample_orders = pd.DataFrame([
        {'symbol': 'BTCUSDT', 'timestamp': 1719820800000, 'side': 'buy', 'quantity': 0.1},
        {'symbol': 'ETHUSDT', 'timestamp': 1719820800000, 'side': 'sell', 'quantity': 5},
    ])
    
    result = simulate_batch_slippage(sample_orders)
    print(result)
