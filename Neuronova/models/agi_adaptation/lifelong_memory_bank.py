import os
import json
import pandas as pd
from datetime import datetime
from typing import Dict, Union

MEMORY_FILE = "data/processed/lifelong_memory_bank.json"

class LifelongMemoryBank:
    def __init__(self, memory_file=MEMORY_FILE, max_entries=10000):
        self.memory_file = memory_file
        self.max_entries = max_entries
        self.memory = self._load_memory()

    def _load_memory(self) -> Dict:
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r") as f:
                    return json.load(f)
            except Exception:
                return {"entries": []}
        return {"entries": []}

    def save_memory(self):
        with open(self.memory_file, "w") as f:
            json.dump(self.memory, f, indent=4)

    def add_entry(self, entry: Dict):
        """
        Adds a trade memory entry.

        Expected fields: {
            "timestamp": ISO string,
            "symbol": str,
            "side": "buy" | "sell",
            "confidence": float,
            "profit_pct": float,
            "features": dict,
            "label": int,
            "regime": str,
            "notes": str
        }
        """
        if len(self.memory["entries"]) >= self.max_entries:
            self.memory["entries"].pop(0)  # FIFO: remove oldest

        self.memory["entries"].append(entry)
        self.save_memory()

    def get_high_value_memories(self, confidence_thresh=0.8, profit_thresh=0.03) -> pd.DataFrame:
        """Return important past trades that can help in continual training"""
        df = pd.DataFrame(self.memory["entries"])
        if df.empty:
            return df

        return df[
            (df["confidence"] >= confidence_thresh) &
            (df["profit_pct"] >= profit_thresh)
        ].sort_values(by="timestamp", ascending=False)

    def sample_batch(self, n=100) -> pd.DataFrame:
        """Random sample for experience replay"""
        df = pd.DataFrame(self.memory["entries"])
        return df.sample(n=min(n, len(df)), random_state=42) if not df.empty else df

    def filter_by_regime(self, regime: str) -> pd.DataFrame:
        df = pd.DataFrame(self.memory["entries"])
        return df[df["regime"] == regime] if not df.empty else df

# ==========================
# ✅ Example Usage
# ==========================
if __name__ == "__main__":
    bank = LifelongMemoryBank()

    # Simulate adding a memory
    entry = {
        "timestamp": datetime.now().isoformat(),
        "symbol": "BTCUSDT",
        "side": "buy",
        "confidence": 0.91,
        "profit_pct": 0.052,
        "features": {"rsi": 28, "vol": 0.02},
        "label": 2,
        "regime": "volatile",
        "notes": "RSI rebound + orderbook divergence"
    }
    bank.add_entry(entry)

    print("🔁 Sample Replay Batch:")
    print(bank.sample_batch(2))

    print("💎 High-Confidence Trades:")
    print(bank.get_high_value_memories())
