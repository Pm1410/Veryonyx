import os
import json
from datetime import datetime
from collections import defaultdict

class TokenChainLogger:
    def __init__(self, log_dir="Neuronova/logs/token_chains"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.logs = defaultdict(list)

    def log_step(self, symbol: str, step_name: str, info: dict):
        """
        Log one step in the decision chain for a token.
        Args:
            symbol (str): e.g., 'BTCUSDT'
            step_name (str): e.g., 'regime_detection', 'ml_prediction'
            info (dict): Relevant data from this step
        """
        timestamp = datetime.utcnow().isoformat()
        log_entry = {
            "timestamp": timestamp,
            "step": step_name,
            "data": info
        }
        self.logs[symbol].append(log_entry)

    def save(self, symbol: str):
        """
        Save the log chain of a token to disk.
        """
        if symbol not in self.logs:
            return

        filename = f"{symbol}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        path = os.path.join(self.log_dir, filename)
        with open(path, "w") as f:
            json.dump(self.logs[symbol], f, indent=2)
        print(f"[✓] Chain log saved for {symbol}: {path}")

    def reset(self, symbol: str = None):
        """
        Reset log memory (either one symbol or all).
        """
        if symbol:
            self.logs[symbol] = []
        else:
            self.logs = defaultdict(list)

    def get_chain(self, symbol: str):
        """
        Get the full decision chain for a token.
        """
        return self.logs.get(symbol, [])

# === Example Usage ===
if __name__ == "__main__":
    logger = TokenChainLogger()

    logger.log_step("BTCUSDT", "regime_detection", {"regime": 1, "strategy": "trend_following"})
    logger.log_step("BTCUSDT", "ml_prediction", {"prob_up": 0.62})
    logger.log_step("BTCUSDT", "rl_prediction", {"action": "buy", "prob": 0.68})
    logger.log_step("BTCUSDT", "meta_decision", {"final_signal": "long", "confidence": 0.72})

    logger.save("BTCUSDT")
