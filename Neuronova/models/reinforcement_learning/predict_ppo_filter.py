import os
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from simulate_rl_env import MultiTFMultiSymbolEnv

# === CONFIG ===
os.chdir(r"C:\Users\Prateek Mukherjee\Veyronyx\Neuronova")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = "15m"
TIMEFRAMES = [INTERVAL]

RL_INPUT_PATH = "data"
OUTPUT_PATH = "prediction/ppo_filter"
MODEL_DIR = "models/rl"




def load_rl_input(symbol, tf):
    path = os.path.join(RL_INPUT_PATH, symbol, tf, "live_rl_input.parquet")
    if not os.path.exists(path):
        print(f"❌ Missing: {path}")
        return None
    try:
        df = pd.read_parquet(path)
        df.dropna(inplace=True)
        return df if not df.empty else None
    except Exception as e:
        print(f"❌ Load failed for {symbol}-{tf}: {e}")
        return None


def load_all_data(symbols, timeframes):
    df_dict = {}
    for sym in symbols:
        tf_map = {}
        for tf in timeframes:
            df = load_rl_input(sym, tf)
            if df is not None:
                tf_map[tf] = df
        if len(tf_map) == len(timeframes):
            df_dict[sym] = tf_map
    return df_dict


def predict_ppo_decisions():
    df_dict = load_all_data(SYMBOLS, TIMEFRAMES)
    if not df_dict:
        print("❌ No valid data for prediction.")
        return

    # Create environment
    env = DummyVecEnv([lambda: MultiTFMultiSymbolEnv(df_dict)])

    # Load PPO model trained on ALL SYMBOLS
    model_path = os.path.join(MODEL_DIR, f"ppo_agent_all_{INTERVAL}.zip")
    if not os.path.exists(model_path):
        print(f"❌ PPO model not found: {model_path}")
        return

    model = PPO.load(model_path, device=DEVICE)

    obs = env.reset()
    if isinstance(obs, tuple):  # Gym >= 0.26
        obs = obs[0]

    decisions = []
    action_labels = ["hold", "short", "long"]  # ✅ align with soft_preds

    for step in range(env.envs[0].max_steps):
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)

        action, _ = model.predict(obs, deterministic=True)

        step_out = env.step(action)
        if len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = [a or b for a, b in zip(terminated, truncated)]
        else:
            obs, reward, done, info = step_out

        action = action.squeeze()  # make sure it's 1D: shape (n,)

        for i, sym in enumerate(SYMBOLS):
            try:
                tf = TIMEFRAMES[0]
                idx = env.envs[0].current_idx[sym][tf]
                ts = df_dict[sym][tf].iloc[idx]["timestamp"]
            except Exception:
                ts = "unknown"

            sym_info = info[0].get(sym, {})

            action_val = int(action[i])
            signal = action_labels[action_val]

            # Convert signal to soft_pred compatible position: 0=hold, 1=short, 2=long
            position_map = {"hold": 0, "short": 1, "long": 2}
            position = position_map.get(signal, 0)

            decisions.append({
                "timestamp": ts,
                "symbol": sym,
                "ppo_signal": signal,
                "step": step,
                "reward": sym_info.get("reward", 0.0),
                "price": sym_info.get("price", 0.0),
                "position": position
            })

        if done[0]:
            break

    df = pd.DataFrame(decisions)
    out_path = os.path.join(OUTPUT_PATH, "ppo_filtered_signals.parquet")
    df.to_parquet(out_path, index=False)
    print(f"✅ PPO predictions saved to {out_path}")


# === Entry ===
if __name__ == "__main__":
    predict_ppo_decisions()
