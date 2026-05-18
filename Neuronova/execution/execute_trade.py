import os
import yaml
import ccxt
import pandas as pd
from datetime import datetime
from risk.risk_manager import is_trade_allowed
from utils.log_trade import log_trade_entry

# === Load Config ===
CONFIG_PATH = os.path.join("Neuronova", "config", "inference_config.yaml")
with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

exchange_cfg = cfg.get('exchange', {})
exchange_id = exchange_cfg.get('id', 'binance')
exchange_class = getattr(ccxt, exchange_id)
exchange = exchange_class({
    'apiKey': exchange_cfg.get('api_key', ''),
    'secret': exchange_cfg.get('secret', ''),
    'enableRateLimit': True
})

# === Order Execution ===
def execute_trade(signal: dict):
    """
    Places a market order with attached TP/SL using OCO if supported.
    Logs trade and returns order info.
    """
    symbol = signal['symbol']
    direction = signal['direction']
    size = signal['position_size']
    tp_pct = signal['tp']
    sl_pct = signal['sl']

    # Check risk manager before proceeding
    if not is_trade_allowed(symbol, size, current_pnl_pct=0.0):
        print("🚫 Trade blocked by risk manager")
        return None

    # Compute amount to trade
    balance = exchange.fetch_balance()
    asset, quote = symbol[:-4], symbol[-4:]
    quote_balance = balance['free'].get(quote, 0)
    market_price = exchange.fetch_ticker(symbol)['last']
    amount = (quote_balance * size) / market_price

    side = 'buy' if direction == 'LONG' else 'sell'

    # Place market entry order
    try:
        entry_order = exchange.create_order(symbol, 'market', side, round(amount, 6))
        entry_price = float(entry_order['average'] or entry_order['price'])
        print(f"📈 Entry order executed: {entry_order}")
    except Exception as e:
        print(f"❌ Entry order failed: {e}")
        return None

    # Place TP/SL OCO orders if supported
    try:
        tp_price = entry_price * (1 + tp_pct) if side == 'buy' else entry_price * (1 - tp_pct)
        sl_price = entry_price * (1 - sl_pct) if side == 'buy' else entry_price * (1 + sl_pct)
        params = {'stopPrice': round(sl_price, 2)}
        oco_order = exchange.create_order(symbol, 'limit', 'sell' if side == 'buy' else 'buy', round(amount, 6), round(tp_price, 2), params)
        print(f"🎯 OCO TP/SL orders placed: {oco_order}")
    except Exception as e:
        print(f"⚠️ OCO order failed: {e}")

    # Log trade entry
    log_trade_entry(symbol=symbol,
                    interval=signal.get('interval', 'live'),
                    direction=direction,
                    position_size=size,
                    tp=tp_pct,
                    sl=sl_pct,
                    entry_price=entry_price)

    return {'entry_order': entry_order, 'oco_order': oco_order}

# === Example invocation ===
if __name__ == '__main__':
    # Load last signal
    df = pd.read_csv(cfg['data_paths']['realtime_output'])
    signal = df.iloc[-1].to_dict()
    execute_trade(signal)
