import os
import sys
import json
import yaml
import subprocess
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.evolutionary.population_manager import load_population
from utils.logger import info


VENV_PYTHON = sys.executable  # Use current Python env


def evaluate_population(agent_list, reward_weights):
    info("📊 Evaluating population fitness...")
    scores = {}

    for agent in agent_list:
        try:
            if isinstance(agent, str):
                aid = agent
                agent = {"id": aid, "path": f"Neuronova/models_trained/{aid}"}
            else:
                aid = agent.get("id")
                if not aid:
                    raise ValueError("Missing agent ID")

            metrics = load_agent_metrics(agent)
            score = compute_weighted_score(metrics, reward_weights)
            agent["score"] = round(score, 4)
            scores[aid] = round(score, 4)

            # Pretty print key metrics for user info
            info(
                f"🏁 {aid} → score: {score:.4f} "
                f"(win_rate: {metrics.get('win_rate', 0):.2f}, sharpe: {metrics.get('sharpe', 0):.2f}, "
                f"darwin_score: {metrics.get('darwin_score', 0):.2f}, "
                f"drawdown: {metrics.get('drawdown', 0):.6f}, volatility: {metrics.get('volatility', 0):.6f})"
            )

        except Exception as e:
            scores[aid] = 0.0
            agent["score"] = 0.0
            info(f"⚠️ Skipping {aid} → fallback score 0.0 due to error: {str(e)}")

    return scores


def load_agent_metrics(agent, retry=1):
    aid = agent.get("id")
    if not aid:
        raise ValueError("Agent ID missing")

    agent_path = agent.get("path", f"Neuronova/models_trained/{aid}")
    if not agent_path.startswith("Neuronova"):
        agent_path = os.path.join("Neuronova", agent_path)

    result_json = os.path.join(agent_path, "eval_result.json")

    # Attempt training if eval JSON file is missing and retry allowed
    if not os.path.exists(result_json) and retry > 0:
        info(f"⏳ {aid} → eval_result.json missing, triggering training...")

        try:
            subprocess.run(
                [VENV_PYTHON, "Neuronova/models/evolutionary/train_agent_worker.py", aid],
                check=True
            )
            time.sleep(1)  # brief wait before checking result
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"{aid} → training failed: {str(e)}")

    if not os.path.exists(result_json):
        raise FileNotFoundError(f"eval_result.json not found in {agent_path}")

    with open(result_json, 'r') as f:
        metrics_json = json.load(f)

    required_keys = [
        "reward_mean", "reward_win_rate", "reward_sharpe",
        "darwin_score", "drawdown_penalty", "volatility"
    ]
    missing_keys = [k for k in required_keys if k not in metrics_json]
    if missing_keys:
        raise ValueError(f"Missing required keys in eval_result.json: {missing_keys}")

    # Map or extract metrics
    return {
        "pnl": metrics_json.get("pnl", 0.0),
        "win_rate": metrics_json.get("reward_win_rate", 0.0),
        "sharpe": metrics_json.get("reward_sharpe", 0.0),
        "drawdown": abs(metrics_json.get("drawdown_penalty", 0.0)),  # abs to make positive max drawdown
        "volatility": metrics_json.get("volatility", 0.0),
        "darwin_score": metrics_json.get("darwin_score", 0.0)
    }


def compute_weighted_score(metrics, weights):
    # Prefer darwin_score if present
    if "darwin_score" in metrics and metrics["darwin_score"] != 0.0:
        return metrics["darwin_score"]

    # Otherwise calculate weighted sum (normalize sharpe, drawdown, etc. appropriately)
    return (
        weights.get("win_rate", 0.0) * metrics.get("win_rate", 0.0) +
        weights.get("sharpe", 0.0) * (metrics.get("sharpe", 0.0) / 5.0) +
        weights.get("drawdown", 0.0) * (1 - metrics.get("drawdown", 0.0) / 100.0) +
        weights.get("volatility_resistance", 0.0) * (1 - metrics.get("volatility", 0.0) / 5.0)
    )


CONFIG_PATH = "Neuronova/config/darwin_config.yaml"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    config = load_config()
    reward_cfg_path = os.path.join(os.path.dirname(CONFIG_PATH), "best_reward_config.yaml")
    if config.get("use_existing_reward", True) and os.path.exists(reward_cfg_path):
        with open(reward_cfg_path, "r", encoding="utf-8") as f:
            best_reward = yaml.safe_load(f)
        config["reward_weights"] = best_reward.get("reward_weights", {})

    population, registry = load_population()
    info(f"Loaded {len(population)} agents.")

    # Evaluate fitness for each agent
    scores = evaluate_population(population, config["reward_weights"])
    for agent in population:
        aid = agent["id"]
        agent["score"] = scores.get(aid, 0.0)
