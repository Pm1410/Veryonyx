import os
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from collections import defaultdict

# ========== Config ==========
ROOT = "Neuronova"
PRED_DIR = os.path.join(ROOT, "prediction")
LABEL_PATH = os.path.join(ROOT, "data/{symbol}_{interval}/labeled.csv")
LOG_DIR = os.path.join(ROOT, "logs/selfplay")
os.makedirs(LOG_DIR, exist_ok=True)

# ========== Arena Engine ==========
class SelfPlayArena:
    def __init__(self, symbol="BTCUSDT", interval="15", agents=None, score_fn=None):
        self.symbol = symbol
        self.interval = interval
        self.agents = agents or {}
        self.score_fn = score_fn or self.default_score
        self.results = []

        self.label_df = pd.read_csv(LABEL_PATH.format(symbol=symbol, interval=interval), parse_dates=["timestamp"])
        self.label_df.set_index("timestamp", inplace=True)

    def load_predictions(self):
        preds = {}
        for name, path in self.agents.items():
            full_path = os.path.join(PRED_DIR, f"{self.symbol}_{self.interval}m", f"{path}.csv")
            if not os.path.exists(full_path):
                print(f"❌ Missing prediction file for agent: {name}")
                continue
            df = pd.read_csv(full_path, parse_dates=["timestamp"]).set_index("timestamp")
            preds[name] = df
        return preds

    def default_score(self, pred, label):
        """
        Score: +1 for exact match, -0.5 for incorrect.
        Optionally could reward partial match (e.g., 1 vs 2 = small penalty).
        """
        return 1.0 if pred == label else -0.5

    def run_match(self):
        preds = self.load_predictions()
        if len(preds) < 2:
            print("❌ Need at least 2 agents to run self-play arena.")
            return

        timestamps = self.label_df.index
        battle_log = []

        for ts in timestamps:
            row = {"timestamp": ts}
            label = self.label_df.loc[ts, "label"] if ts in self.label_df.index else None
            if pd.isna(label):
                continue

            for name, df in preds.items():
                if ts not in df.index:
                    row[f"{name}_pred"] = -1
                    row[f"{name}_score"] = np.nan
                    continue

                probs = df.loc[ts, ["prob_down", "prob_neutral", "prob_up"]].values
                pred = np.argmax(probs)
                score = self.score_fn(pred, label)

                row[f"{name}_pred"] = pred
                row[f"{name}_score"] = score

            battle_log.append(row)

        df_battle = pd.DataFrame(battle_log).set_index("timestamp")
        self.results = df_battle

    def summary(self):
        summary = {}
        if not isinstance(self.results, pd.DataFrame) or self.results.empty:
            print("⚠️ No results to summarize.")
            return summary

        for name in self.agents.keys():
            col = f"{name}_score"
            if col in self.results.columns:
                scores = self.results[col].dropna()
                summary[name] = {
                    "total_score": scores.sum(),
                    "mean_score": scores.mean(),
                    "std_score": scores.std(),
                    "win_rate": (scores > 0).mean(),
                    "loss_rate": (scores < 0).mean(),
                }

        return pd.DataFrame(summary).T.sort_values("total_score", ascending=False)

    def save_logs(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(LOG_DIR, f"{self.symbol}_{self.interval}m_arena_{ts}.csv")
        self.results.to_csv(csv_path)
        print(f"📁 Arena results saved to {csv_path}")

        leaderboard = self.summary()
        leaderboard_path = os.path.join(LOG_DIR, f"{self.symbol}_{self.interval}m_leaderboard_{ts}.csv")
        leaderboard.to_csv(leaderboard_path)
        print(f"🏆 Leaderboard saved to {leaderboard_path}")


# ========== Run Self-Play ==========
if __name__ == "__main__":
    agents = {
        "meta": "meta",
        "transformer": "transformer",
        "lstm": "lstm",
        "ngboost": "ngboost",
        # Add more if needed
    }

    arena = SelfPlayArena(symbol="BTCUSDT", interval="15", agents=agents)
    arena.run_match()
    leaderboard = arena.summary()
    print("\n🏁 Self-Play Leaderboard:")
    print(leaderboard)

    arena.save_logs()
