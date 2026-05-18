import os
import json
import time
from datetime import datetime

from execution.simulate_slippage import simulate_slippage
from utils.log_trade import log_trade_event

# === Config ===
ROOT = "Neuronova"
MODE = "backtest"  # "live" or "backtest"
TRADE_LOG_PATH = os.path.join(ROOT, "logs", "paper_trades.jsonl")

FEE_RATE = 0.0006  # 0.06% taker fee
LEVERAGE = 5
LIQUIDATION_BUFFER = 0.9  # buffer factor before liquidation triggers

# === Portfolio State ===
portfolio = {
    "USDT": 1000.0,
    "positions": {},  # symbol: {side, entry_price, qty, unrealized_pnl}
}


# === Core Trade Execution ===
def execute_trade(symbol: str, timestamp: int, side: str, quantity: float):
    """
    Simulate a trade execution with slippage and update portfolio.

    Args:
        symbol (str): e.g. 'BTCUSDT'
        timestamp (int): epoch ms
        side (str): 'buy' or 'sell'
        quantity (float): amount of base asset to trade
    """
    global portfolio

    avg_price = simulate_slippage(symbol, timestamp, side, quantity)
    fee = avg_price * quantity * FEE_RATE

    if side == "buy":
        cost = avg_price * quantity + fee
        if portfolio["USDT"] < cost:
            print(f"[PAPER_TRADER] Not enough USDT to buy {quantity} {symbol}")
            return
        portfolio["USDT"] -= cost
        portfolio["positions"][symbol] = {
            "side": "long",
            "entry_price": avg_price,
            "quantity": quantity,
        }
    elif side == "sell":
        cost = avg_price * quantity - fee
        if symbol not in portfolio["positions"]:
            print(f"[PAPER_TRADER] No position to sell {symbol}")
            return
        position = portfolio["positions"][symbol]
        pnl = (avg_price - position["entry_price"]) * position["quantity"] * LEVERAGE
        portfolio["USDT"] += cost + pnl
        del portfolio["positions"][symbol]

    # === Log ===
    log = {
        "timestamp": timestamp,
        "symbol": symbol,
        "side": side,
        "price": avg_price,
        "quantity": quantity,
        "fee": fee,
        "balance": portfolio["USDT"],
    }
    log_trade_event(TRADE_LOG_PATH, log)
    print(f"[PAPER_TRADE] {side.upper()} {quantity} {symbol} @ {avg_price:.2f} | Balance: {portfolio['USDT']:.2f}")


# === Mark-to-Market Update (Unrealized PnL) ===
def update_unrealized_pnl(symbol: str, timestamp: int):
    if symbol not in portfolio["positions"]:
        return

    pos = portfolio["positions"][symbol]
    current_price = simulate_slippage(symbol, timestamp, pos["side"], 0.001)  # tiny qty for price
    entry = pos["entry_price"]
    qty = pos["quantity"]

    pnl = (current_price - entry) * qty * LEVERAGE if pos["side"] == "long" else (entry - current_price) * qty * LEVERAGE
    margin = entry * qty / LEVERAGE

    if pnl + margin * LIQUIDATION_BUFFER <= 0:
        print(f"[LIQUIDATION] {symbol} position force closed!")
        del portfolio["positions"][symbol]
    else:
        pos["unrealized_pnl"] = pnl


# === Portfolio Snapshot ===
def get_portfolio_status():
    return {
        "balance": round(portfolio["USDT"], 2),
        "positions": portfolio["positions"]
    }


# === Reset Portfolio ===
def reset_portfolio(initial_balance=1000.0):
    portfolio["USDT"] = initial_balance
    portfolio["positions"] = {}
    print(f"[PAPER_TRADER] Portfolio reset. Starting balance: ${initial_balance}")


# === Example Usage ===
if __name__ == "__main__":
    reset_portfolio()

    # Simulate two trades
    now = int(time.time() * 1000)
    execute_trade("BTCUSDT", now, "buy", 0.01)
    time.sleep(1)
    update_unrealized_pnl("BTCUSDT", now + 2000)
    execute_trade("BTCUSDT", now + 3000, "sell", 0.01)

    print(get_portfolio_status())
