import os
import sys
import yaml
import optuna
import traceback
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.dreamer.dreamer_rl_agent import train_dreamer_ppo
from utils.logger import info

OPTUNA_SAVE_PATH = "Neuronova/models_trained/optuna/"
BEST_REWARD_CONFIG_PATH = "Neuronova/config/best_reward_config.yaml"
AGENT_ID = "optuna_trial"
CONFIG_PATH = "Neuronova/config/dreamer_config.yaml"

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def objective(trial):
    config = load_config(CONFIG_PATH)

    # 🎯 Reward parameters to optimize (now 7 total)
    reward_params = {
        "reward_buy": trial.suggest_float("reward_buy", 0.5, 2.0),
        "reward_sell": trial.suggest_float("reward_sell", 0.5, 2.0),
        "reward_hold": trial.suggest_float("reward_hold", 0.0, 1.5),
        "penalty_action_flip": trial.suggest_float("penalty_action_flip", 0.0, 1.0),
        "reward_scaling": trial.suggest_float("reward_scaling", 0.0001, 0.01),
        "reward_profit": trial.suggest_float("reward_profit", 0.0, 3.0),      # 🆕 bonus for profit
        "penalty_loss": trial.suggest_float("penalty_loss", 0.0, 3.0),        # 🆕 penalty for loss
    }

    config["reward_shaper"] = reward_params

    # ⚙️ Override training for faster tuning
    config["train_steps"] = 200_000
    config["batch_size"] = 2048
    config["train_every"] = 100

    config["paths"] = config.get("paths", {})
    config["paths"]["imagined_data_per_symbol"] = {
        "BTCUSDT": "Neuronova/data/BTCUSDT/15m/imagined_latents.csv",
        "ETHUSDT": "Neuronova/data/ETHUSDT/15m/imagined_latents.csv",
        "SOLUSDT": "Neuronova/data/SOLUSDT/15m/imagined_latents.csv",
    }

    config["symbol_timeframes"] = {
        "BTCUSDT": ["15m"],
        "ETHUSDT": ["15m"],
        "SOLUSDT": ["15m"]
    }

    try:
        result = train_dreamer_ppo(
            config=config,
            agent_id=AGENT_ID,
            optuna_mode=True,
            agent_path=OPTUNA_SAVE_PATH
        )
        score = result.get("score", 0.0)
        if score is None or np.isnan(score):
            score = 0.0
        trial.report(score, step=0)
        info(f"✅ Trial #{trial.number} completed with score: {score:.5f}")
        return score
    except Exception as e:
        print(f"❌ Trial #{trial.number} failed: {e}")
        traceback.print_exc()
        return 0.0

def main():
    os.makedirs(OPTUNA_SAVE_PATH, exist_ok=True)
    info("🎯 Starting Optuna reward tuning with 25 trials and 100 epochs each...")
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=25)

    best_params = study.best_params
    info(f"🏆 Best reward config: {best_params}")

    best_config = {"reward_shaper": best_params}

    with open(BEST_REWARD_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(best_config, f, sort_keys=False)

    info(f"✅ Saved best reward config → {BEST_REWARD_CONFIG_PATH}")
    return best_params

if __name__ == "__main__":
    main()
