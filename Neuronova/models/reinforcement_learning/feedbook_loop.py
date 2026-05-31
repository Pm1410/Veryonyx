import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import argparse
import subprocess
import yaml
import numpy as np
from stable_baselines3 import PPO
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from models.reinforcement_learning.generate_rl_input import load_rl_input_data

def evaluate_policy(agent_path: str, symbols, timeframes) -> float:
    """Run the saved PPO policy over the whole dataset and return total reward."""
    cfg_path = os.path.join(agent_path, "config.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    df_dict = load_rl_input_data(symbols=symbols, timeframes=timeframes)
    env = MultiTFMultiSymbolEnv(
        df_dict=df_dict,
        tp_pct=cfg.get("tp_pct", 0.015),
        sl_pct=cfg.get("sl_pct", 0.005),
        max_position_pct=cfg.get("max_position_pct", 0.20),
        fee=cfg.get("fee", 0.0012),
    )

    policy_path = os.path.join(agent_path, "ppo_policy.pth")
    model = PPO.load(policy_path, env=env)

    obs, _ = env.reset()
    done = False
    total_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        total_reward += reward
    return total_reward

def main(args):
    symbol = args.symbol
    interval = args.interval
    base_path = os.path.abspath(args.base_path)
    max_iter = args.max_iter
    patience = args.patience

    # Ensure base dir exists
    os.makedirs(base_path, exist_ok=True)

    best_reward = -float('inf')
    best_iter = None
    no_improve = 0

    for it in range(1, max_iter + 1):
        print(f"\n=== Iteration {it}/{max_iter} ===")
        iter_path = os.path.join(base_path, f"iter_{it}")
        os.makedirs(iter_path, exist_ok=True)

        # 0️⃣ Run Dreamer Imagination to generate EV Gate latents
        # We run this first so generate_rl_input.py can pick up the freshest imagined PnL
        print("🧠 Running Dreamer World Model to simulate future outcomes...")
        # Update config to point to best model if we have one
        if best_iter is not None:
            best_model_path = os.path.join(base_path, "best_model", "ppo_policy.pth")
            # We would theoretically update dreamer_config.yaml here to point to best_model_path
            # For now, simulate_imagination defaults to whatever is configured.
        
        imagine_cmd = [sys.executable, "models/dreamer/simulate_imagination.py"]
        try:
            subprocess.run(imagine_cmd, cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")), check=True)
        except subprocess.CalledProcessError as e:
            print(f"⚠️ Imagination step failed or skipped: {e}")

        # 1️⃣ Train
        print("🚀 Running RL PPO Training...")
        train_cmd = [sys.executable, "models/reinforcement_learning/train_rl_agent.py",
                     "--symbol", symbol, "--interval", interval, "--agent_path", iter_path]
        subprocess.run(train_cmd, cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")), check=True)

        # 2️⃣ Evaluate
        print("⚖️ Evaluating policy...")
        reward = evaluate_policy(iter_path, [symbol], [interval])
        print(f"[Iter {it}] Cumulative reward: {reward:.4f}")

        # 3️⃣ Keep best
        if reward > best_reward:
            best_reward = reward
            best_iter = it
            no_improve = 0
            # Copy best model to a known location
            best_model_dir = os.path.join(base_path, "best_model")
            if os.path.exists(best_model_dir):
                subprocess.run(["rm", "-rf", best_model_dir])
            subprocess.run(["cp", "-r", iter_path, best_model_dir])
            print("✅ New best model saved!")
        else:
            no_improve += 1
            print(f"⚠️ No improvement (patience {no_improve}/{patience})")
            if no_improve >= patience:
                print(f"🔚 Early stopping after {it} iterations (no improvement).")
                break

    # 4️⃣ Inference with best model
    if best_iter is None:
        print("❌ No successful model was trained.")
        return
    best_dir = os.path.join(base_path, "best_model")
    print(f"\n🏆 Generating final inference CSV from best model (Iter {best_iter})...")
    infer_cmd = [sys.executable, "models/reinforcement_learning/inference_rl_agent.py",
                 "--symbol", symbol,
                 "--interval", interval,
                 "--agent_path", best_dir,
                 "--output", os.path.join(best_dir, "predictions.csv")]
    subprocess.run(infer_cmd, cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")), check=True)
    print(f"✅ Full Pipeline Complete. Predictions saved to {os.path.join(best_dir, 'predictions.csv')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feedbook loop for RL execution layer")
    parser.add_argument("--symbol", type=str, default="SOLUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--base_path", type=str, required=True, help="Base directory to store iter folders")
    parser.add_argument("--max_iter", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    main(args)
