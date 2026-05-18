# === utils/evolution_logger.py ===
import csv
import os
from datetime import datetime

CSV_FILE = "models/evolutionary/evolution_history.csv"

# === Initialize evolution log ===
def init_evolution_log(csv_path: str = CSV_FILE):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "generation", "agent_id", "parent_id", "mutation",
                "mutation_count", "agent_type", "score", "win", "sharpe",
                "drawdown", "volatility", "status", "mutations"
            ])

# === Log evolution step for a new agent ===
def log_evolution(
    generation: int,
    agent_id: str,
    parent_id: str,
    mutation: str,
    score: float,
    win: float,
    sharpe: float,
    drawdown: float,
    volatility: float,
    status: str = "mutated",
    mutations: list = None,
    agent_type: str = "dreamer",
    csv_path: str = CSV_FILE
):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if mutations is None:
        mutations = []

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            generation,
            agent_id,
            parent_id,
            mutation,
            len(mutations),
            agent_type,
            round(score, 4),
            round(win, 4),
            round(sharpe, 4),
            round(drawdown, 4),
            round(volatility, 4),
            status,
            "+".join(mutations)
        ])
