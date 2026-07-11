import os
import sys
import json
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime


# === Path Setup ===
ROOT = "Neuronova"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(PROJECT_ROOT)
sys.path.append(os.path.abspath(ROOT))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from utils.logger import logger as _log
from models.reinforcement_learning.evaluate_rl_agent import evaluate_rl


# === Load Config ===
def load_config(config_path):
    with open(config_path, 'r') as f:
        if config_path.endswith((".yaml", ".yml")):
            return yaml.safe_load(f)
        elif config_path.endswith(".json"):
            return json.load(f)
        else:
            raise ValueError("Unsupported config format: must be .yaml or .json")


# === Save Evaluation Summary (JSON) ===
def save_eval_summary(agent_id, metrics):
    eval_dir = os.path.join("Neuronova", "models_trained", f"{agent_id}")
    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, "eval_result.json")
    with open(eval_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    _log.success(f"✅ Saved evaluation summary: {eval_path}")


# === Save Rewards to CSV ===
def save_eval_results_csv(agent_id, metrics):
    rewards = metrics.get("rewards", [])
    prices = metrics.get("prices", [])
    actions = metrics.get("actions", [])
    equity_curve = metrics.get("equity_curve", [])


    step_count = max(len(rewards), len(prices), len(actions), len(equity_curve))
    if step_count == 0:
        _log.warning("⚠️ No per-step data found — eval CSV not saved.")
        return
    print(f"[DEBUG] Array lengths — rewards: {len(rewards)}, prices: {len(prices)}, actions: {len(actions)}, equity: {len(equity_curve)}")


    # Pad all arrays to same length
    def pad(arr):
        return arr + [np.nan] * (step_count - len(arr))
    def pad_prices(arr):
        if not arr:
            return []
        pad_len = step_count - len(arr)
        if pad_len > 0:
            arr = arr + [arr[-1]] * pad_len  # Repeat last valid price instead of NaN
        return arr


    df = pd.DataFrame({
        "step": list(range(step_count)),
        "reward": pad(rewards),
        "price": pad_prices(prices),
        "action": pad(actions),
        "equity": pad(equity_curve)
    })


    eval_dir = os.path.join("Neuronova", "models_trained", agent_id)
    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, "eval_results.csv")
    df.to_csv(eval_path, index=False)
    _log.info(f"📄 Saved detailed step-wise Darwin eval CSV to: {eval_path}")


# === Calculate Darwin Score (best improved formula) ===
def calculate_darwin_score(equity_curve, initial_equity=1000,
                           reward_win_rate=0.0, reward_sharpe=0.0, consistency_score=0.0,
                           max_drawdown=0.0, volatility=0.0):
    equity_curve = np.array(equity_curve, dtype=np.float32)
    if len(equity_curve) < 2:
        return {}

    final_equity = equity_curve[-1]
    normalized_profit = (final_equity - initial_equity) / initial_equity

    # Use the new formula emphasizing spread and impact
    final_score = (
        normalized_profit                     # Total return (%)
        + reward_win_rate * 5                 # Win rate impact
        + reward_sharpe * 10                  # Sharpe ratio impact
        + consistency_score * 2               # Consistency
        - max_drawdown * 10                   # Drawdown penalty
        - volatility * 200                    # Volatility penalty (sharply scaled)
    )

    return {
        "normalized_profit": float(normalized_profit),
        "survival_bonus": 1.0 if final_equity > 0 else -1.0,
        "reward_win_rate": float(reward_win_rate),
        "reward_sharpe": float(reward_sharpe),
        "consistency_score": float(consistency_score),
        "max_drawdown": float(max_drawdown),
        "drawdown_penalty": -float(max_drawdown) * 10,
        "volatility": float(volatility),
        "darwin_score": float(final_score),
    }


# === Normalize and Enrich Metrics ===
def enrich_metrics(metrics):
    rewards = metrics.get("rewards", [])
    equity = metrics.get("equity_curve", [])
    initial_equity = metrics.get("initial_equity", 1000)

    if rewards:
        rewards_np = np.array(rewards)
        metrics["reward_mean"] = float(np.mean(rewards_np))
        metrics["reward_std"] = float(np.std(rewards_np))
        metrics["reward_min"] = float(np.min(rewards_np))
        metrics["reward_max"] = float(np.max(rewards_np))
        metrics["reward_sharpe"] = float(np.mean(rewards_np) / (np.std(rewards_np) + 1e-8))
        metrics["reward_win_rate"] = float(np.mean([1 if r > 0 else 0 for r in rewards_np]))

    if equity:
        equity_np = np.array(equity, dtype=np.float32)
        peak = np.maximum.accumulate(equity_np)
        drawdowns = peak - equity_np
        max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
        returns = np.diff(equity_np) / equity_np[:-1]
        volatility = float(np.std(returns)) if len(returns) > 0 else 0.0

        # Consistency score reused from previous logic (optional)
        max_risk_expected = 0.05
        risk = volatility
        consistency_score = np.clip(1 - (risk / max_risk_expected), -1, 1)

        darwin_metrics = calculate_darwin_score(
            equity_curve=equity,
            initial_equity=initial_equity,
            reward_win_rate=metrics.get("reward_win_rate", 0.0),
            reward_sharpe=metrics.get("reward_sharpe", 0.0),
            consistency_score=consistency_score,
            max_drawdown=max_drawdown,
            volatility=volatility
        )
        metrics.update(darwin_metrics)

        metrics["drawdown"] = max_drawdown
        metrics["volatility"] = volatility
        metrics["consistency_score"] = consistency_score

    if "action_confidence" in metrics:
        conf = np.array(metrics["action_confidence"])
        metrics["avg_confidence"] = float(np.mean(conf))
        metrics["min_confidence"] = float(np.min(conf))
        metrics["max_confidence"] = float(np.max(conf))

    if "actions" in metrics:
        actions_np = np.array(metrics["actions"], dtype=int)
        metrics["action_counts"] = {
            "hold_flat": int(np.sum(actions_np == 0)),
            "execute": int(np.sum(actions_np == 1)),
            "close": int(np.sum(actions_np == 2)),
            "reduce": int(np.sum(actions_np == 3)),
            "hold_pos": int(np.sum(actions_np == 4)),
        }

    return metrics


# === Main Evaluation Entry ===
def evaluate_darwin_agent(config_path: str):

    config = load_config(config_path)
    agent_id = config.get("agent_id") or config.get("id") or f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    _log.info(f"📊 Evaluating agent: {agent_id}")

    num_actions = config.get("agent", {}).get("num_actions", 5)
    if num_actions != 5:
        _log.warning(f"⚠️ WARNING: Agent {agent_id} has {num_actions} actions — expected 5")

    try:
        eval_cfg = config.get("eval", {})
        symbols = eval_cfg.get("symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "DOGEUSDT", "BNBUSDT"])
        interval = eval_cfg.get("interval", "15m")
        episodes = eval_cfg.get("episodes", 10)
        max_steps = eval_cfg.get("max_steps", None)
        reward_shaping = eval_cfg.get("reward_shaping", False)

        model_path = config.get("paths", {}).get("ppo_policy")
        if model_path:
            model_path = os.path.abspath(model_path)
        if not model_path or not os.path.isfile(model_path):
            _log.warning(f"⚠️ Skipping evaluation — model not found for {agent_id} at {model_path}")
            return {
                "agent_id": agent_id,
                "status": "skipped",
                "score": 0.0
            }

        if max_steps:
            _log.info(f"⏱️ Limiting evaluation to max_steps = {max_steps}")
        if reward_shaping:
            _log.info("🧠 Using reward shaping during evaluation")

        metrics = evaluate_rl(
            symbols=symbols,
            intervals=[interval],
            episodes=episodes,
            model_path=model_path,
            reward_shaping=reward_shaping,
            max_steps=max_steps
        )

        metrics["agent_id"] = agent_id
        metrics = enrich_metrics(metrics)

        save_eval_summary(agent_id, metrics)
        save_eval_results_csv(agent_id, metrics)

        if "action_counts" in metrics and "reward_mean" in metrics:
            counts = metrics["action_counts"]
            summary = " | ".join([f"{k.upper()}: {v}" for k, v in counts.items()])
            _log.info(f"📊 Agent Summary → [{summary}] | Mean Reward: {metrics['reward_mean']:.4f}")

        return metrics

    except Exception as e:
        _log.error(f"❌ Evaluation failed for {agent_id}: {e}")
        return {
            "agent_id": agent_id,
            "status": "failed",
            "error": str(e)
        }


# === CLI Entrypoint ===
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to agent config file (.yaml or .json)")
    args = parser.parse_args()
    evaluate_darwin_agent(args.config)
