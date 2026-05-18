import os
import yaml
import ccxt
import pandas as pd
from datetime import datetime

# === Config ===
# Load config from inference_config.yaml
CONFIG_PATH = os.path.join("Neuronova", "config", "inference_config.yaml")
with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

# Exchange setup (example: Bybit or Binance)
exchange_config = cfg.get('exchange', {})
exchange_id = exchange_config.get('id', 'binance')
exchange_class = getattr(ccxt, exchange_id)
exchange = exchange_class({
    'apiKey': exchange_config.get('api_key', ''),
    'secret': exchange_config.get('secret', ''),
    'enableRateLimit': True
})

# === Signal to Order ===
def signal_to_order(signal: dict):
    """
    Convert a signal dict to an order on the exchange.
    signal: {
        'symbol': str,
        'direction': 'LONG'/'SHORT',
        'position_size': float (fraction of balance),
        'tp': float (percent),
        'sl': float (percent)
    }
    """
    symbol = signal['symbol']
    direction = signal['direction']
    size_fraction = signal['position_size']

    # Fetch balance and compute order size
    balance = exchange.fetch_balance()
    asset, quote = symbol[:-4], symbol[-4:]
    quote_balance = balance['free'].get(quote, 0)
    market_price = exchange.fetch_ticker(symbol)['last']
    amount = (quote_balance * size_fraction) / market_price

    # Prepare order parameters
    params = {
        'symbol': symbol,
        'type': 'market',
        'side': 'buy' if direction == 'LONG' else 'sell',
        'amount': round(amount, 6)
    }

    # Place order
    try:
        order = exchange.create_order(**params)
        print(f"📈 Order placed: {order}")
        return order
    except Exception as e:
        print(f"❌ Order failed: {e}")
        return None

# === Example usage ===
if __name__ == '__main__':
    # Load the last signal
    df = pd.read_csv(os.path.join(cfg['data_paths']['realtime_output']))
    signal = df.iloc[-1].to_dict()
    signal_to_order(signal)
