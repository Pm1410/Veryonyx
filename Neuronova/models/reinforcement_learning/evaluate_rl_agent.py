import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import multiprocessing as mp
from multiprocessing import cpu_count
import torch
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.reinforcement_learning import simulate_rl_env
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from utils import logger as _log
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from models.ssl_encoder import load_ssl_encoder

ROOT = "Neuronova"
MODEL_PATH = os.path.join(ROOT, "models_trained/dreamer_000003/ppo_policy.pth")
SSL_ENCODER_DIR = os.path.join(ROOT, "models/trained/ssl")
DETAILED_PATH = os.path.join(ROOT, "reporting", "rl_evaluation_detailed.csv")
SUMMARY_PATH = os.path.join(ROOT, "reporting", "backtest_summary.csv")

SYMBOLS = ["BTCUSDT", "ETH", "SOLUSDT"]
INTERVALS = ["15m"]
EPISODES = 10
STEP_CAP = 1000
SEED = 42

ENC_INPUT_DIM = 232
ENC_MODEL_DIM = 64
ENC_NHEAD = 4
ENC_NUM_LAYERS = 2
ENC_LATENT_DIM = 22

def sharpe_ratio(returns: np.ndarray, freq: float = 1.0):
    std = returns.std()
    return 0.0 if std == 0 or np.isnan(std) else (returns.mean() / std) * np.sqrt(freq)

def load_df_dict(symbols, timeframes, data_folder="Neuronova/data", filename="labeled.parquet"):
    df_dict = {}
    for symbol in symbols:
        df_dict[symbol] = {}
        for tf in timeframes:
            file_path = os.path.join(data_folder, symbol, tf, filename)
            if not os.path.exists(file_path):
                print(f"⚠️ Missing: {file_path}")
                continue
            try:
                df = pd.read_parquet(file_path)
                if df.empty or len(df) < 5 or len(df.columns) < 5:
                    print(f"⚠️ Skipping: {symbol}-{tf} due to insufficient data")
                    continue
                df_dict[symbol][tf] = df
            except Exception as e:
                print(f"❌ Error loading {symbol}-{tf}: {e}")
    return df_dict

def load_dreamer_policy(path, obs_dim=22, action_dim=3, device="cuda"):
    policy = DreamerPPOPolicy(obs_dim=obs_dim, action_dim=action_dim).to(device)
    state_dict = torch.load(path, map_location=device)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy

def select_action_with_auto_encoder(
    policy, encoder, obs,
    input_dim=232, latent_dim=22, device="cuda",
    symbol=None, interval=None, step_count=None,
):
    obs = np.asarray(obs, dtype=np.float32).flatten()
    # print(f"\n[DEBUG] Obs shape before process: {obs.shape}, length: {obs.size} [{symbol} {interval} step {step_count}]")

    # If obs is already a single 22-dim latent, use directly
    if obs.size == latent_dim:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = policy(obs_tensor)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample().item()
        return action

    # If obs is a 2D latent time series, pass whole sequence to policy (use only last, or your RL logic)
    if obs.size > latent_dim and obs.size % latent_dim == 0 and (obs.size // latent_dim) < 300:
        obs_tensor = torch.tensor(obs.reshape(-1, latent_dim), dtype=torch.float32).unsqueeze(0).to(device)
        # Use the last latent (you can change to suit your temporal logic)
        latent = obs_tensor[:, -1, :]
        with torch.no_grad():
            logits = policy(latent)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample().item()
        return action

    # Otherwise, it's likely raw, must be encoded
    remainder = obs.size % input_dim
    if obs.size >= input_dim:
        if remainder != 0:
            trimmed_length = obs.size - remainder
            # print(f"[INFO] Trimming obs from {obs.size} to {trimmed_length} for {symbol} {interval} at step {step_count}")
            obs = obs[:trimmed_length]
    else:
        # print(f"[WARN] Skipping step {step_count} for {symbol} {interval}: obs length {obs.size} < input_dim {input_dim}")
        raise ValueError("Observation too short for encoder after trimming.")

    if obs.size < input_dim:
        # print(f"[WARN] Skipping step {step_count} for {symbol} {interval}: obs length {obs.size} < input_dim {input_dim} after trim")
        raise ValueError("Observation too short for encoder after trimming.")

    T = obs.size // input_dim
    obs_tensor = torch.tensor(obs.reshape(T, input_dim), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        latent_seq = encoder(obs_tensor)
        latent = latent_seq.squeeze(0)
        # Use last latent for decision
        if latent.ndim == 2:
            latent = latent[-1, :]
        logits = policy(latent.unsqueeze(0).to(device))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample().item()
    return action




def run_episode(args):
    symbol, interval, ep, model_path, reward_shaping, encoder = args

    df_dict = load_df_dict([symbol], [interval])
    env = MultiTFMultiSymbolEnv(
        df_dict=df_dict,
        symbols=[symbol],
        interval=interval,
        seed=SEED + ep,
        reward_shaping=reward_shaping
    )

    policy = load_dreamer_policy(model_path, obs_dim=ENC_LATENT_DIM, action_dim=3, device="cuda")
    
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    done = False
    total_reward = 0.0
    step_count = 0
    rewards, actions, prices = [], [], []
    t0 = time.time()
    # print(f"[EPISODE START] {symbol} {interval} ep {ep+1}")

    # Warmup: Skip ahead until first valid obs or done
    warmup_count = 0
    while isinstance(obs, np.ndarray) and obs.size < ENC_INPUT_DIM:
        # print(f"[DEBUG][WARMUP] obs.size={obs.size} at step {step_count}. obs[:10]={obs[:10] if obs.size > 0 else obs}")
        obs, _, done, _, _ = env.step(1)
        warmup_count += 1
        step_count += 1
        if done or warmup_count > 50:
            # print("[DEBUG][WARMUP] Terminating early—no valid obs after 50 skips or env.done=True.")
            break
        if isinstance(obs, tuple):
            obs = obs[0]

    while not done and step_count < STEP_CAP:
        if step_count % 100 == 0:
            elapsed = time.time() - t0
            # print(f"[{symbol} {interval}] Episode {ep+1}, Step {step_count}/{STEP_CAP}, Elapsed: {elapsed:.2f}s")
        try:
            action = select_action_with_auto_encoder(
    policy, encoder, obs,
    latent_dim=ENC_LATENT_DIM,
    device="cuda",
    symbol=symbol,
    interval=interval,
    step_count=step_count
)

        except Exception as e:
            print(f"[EVAL SKIP] Step failed: {e}")
            print(f"[DEBUG][FAIL] obs.size={getattr(obs, 'size', 'N/A')} obs[:10]={obs[:10] if isinstance(obs, np.ndarray) and obs.size > 0 else obs}")
            break
        step_result = env.step(action)
        if len(step_result) == 5:
            obs, reward, done, info, _ = step_result
            if not isinstance(info, dict):
                info = {}
        else:
            obs, reward, done, info = step_result
            if not isinstance(info, dict):
                info = {}

        if isinstance(obs, tuple):
            obs = obs[0]

        # print(f"[DEBUG][STEP] {symbol} {interval} ep {ep+1} step {step_count} obs.size={getattr(obs, 'size', 'N/A')} obs[:10]={obs[:10] if isinstance(obs, np.ndarray) and obs.size > 0 else obs}")
        total_reward += reward
        rewards.append(reward)
        step_count += 1
        actions.append(action)
        price_value = info.get("close", np.nan)

# Replace None or NaN with a fallback value (e.g., 0.0 or last valid price)
        if price_value is None or (isinstance(price_value, float) and np.isnan(price_value)):
    # Optional: use last known good price if available, else 0.0
            if prices:
                price_value = prices[-1]
            else:
                price_value = 0.0

        prices.append(price_value)

        # print(f"[DEBUG] Step {step_count} Price appended: {prices[-1]}")

    
    # print(f"[EPISODE END] {symbol} {interval} ep {ep+1}, final_reward={total_reward}, steps={step_count}")

    # In run_episode, after collecting rewards
    initial_equity = 1000
    equity_curve = (initial_equity + np.cumsum(rewards)).tolist()

    peak = np.maximum.accumulate(equity_curve) if equity_curve else np.array([0])
    drawdown = max((peak - equity_curve)) if equity_curve else 0.0
    # print(f"[DEBUG][run_episode END] rewards: {len(rewards)}, prices: {len(prices)}, steps: {step_count}")
    
    assert len(prices) == step_count or (len(prices) == step_count - 1), "Price length mismatch"


    return {
        "symbol": symbol,
        "interval": interval,
        "episode": ep + 1,
        "total_reward": float(total_reward),
        "steps": step_count,
        "max_drawdown": float(drawdown),
        "equity_curve": equity_curve,
        "price_series": prices,
        "actions": actions,
        "initial_equity": 1000,
    }


def evaluate_rl(symbols=SYMBOLS, intervals=INTERVALS, model_path=MODEL_PATH, episodes=EPISODES, reward_shaping=False):
    _log.info(f"🧪 Evaluating PPO RL Agent: symbols={symbols}, intervals={intervals}, episodes={episodes}, shaping={reward_shaping}")
    os.makedirs(os.path.dirname(DETAILED_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)

    # Prepare tasks with respective encoders preloaded
    all_equity_curve, all_prices, all_actions = [], [], []
    tasks = []
    for symbol in symbols:
        for interval in intervals:
            encoder_path = os.path.join(SSL_ENCODER_DIR, f"{symbol}_{interval}_encoder.pth")
            encoder = load_ssl_encoder(encoder_path, input_dim=ENC_INPUT_DIM, model_dim=ENC_MODEL_DIM,
                                       nhead=ENC_NHEAD, num_layers=ENC_NUM_LAYERS, latent_dim=ENC_LATENT_DIM, device="cuda")

            for ep in range(episodes):
                tasks.append((symbol, interval, ep, model_path, reward_shaping, encoder))
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(cpu_count(), len(tasks))) as pool:
        records = pool.map(run_episode, tasks)
    for rec in records:
        ps = rec.get("price_series", [])
        # print(f"[DEBUG] Episode {rec['episode']} price_series length: {len(ps)}")
        all_prices.extend(ps)


    df = pd.DataFrame(records)
    df.to_csv(DETAILED_PATH, index=False)
    _log.success(f"Saved detailed results to {DETAILED_PATH}")

    summary_records = []
    for (symbol, interval), group in df.groupby(["symbol", "interval"]):
        rewards = group["total_reward"].values
        summary_records.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "interval": interval,
            "model": "dreamer_ppo",
            "return_pct": round(rewards.mean() * 100, 4),
            "winrate": round((rewards > 0).mean(), 4),
            "sharpe": round(sharpe_ratio(rewards), 4),
            "avg_steps": int(group["steps"].mean()),
            "avg_max_drawdown": round(group["max_drawdown"].mean(), 4),
        })

    summary_df = pd.DataFrame(summary_records)
    if os.path.exists(SUMMARY_PATH):
        existing = pd.read_csv(SUMMARY_PATH)
        summary_df = pd.concat([existing, summary_df], ignore_index=True)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    _log.success(f"Updated summary at {SUMMARY_PATH}")

    # Aggregate equity curves and trades
    
    offset = 0.0
    for rec in records:
        curve = rec.get("equity_curve", [])
        if curve:
            adjusted_curve = (np.array(curve) + offset).tolist()
            all_equity_curve.extend(adjusted_curve)
            offset = all_equity_curve[-1]
        all_prices.extend(rec.get("price_series", []))
        all_actions.extend(rec.get("actions", []))

    return {
        "rewards": df["total_reward"].tolist(),
        "equity_curve": all_equity_curve,
        "initial_equity": 1000,
        "prices": all_prices,
        "actions": all_actions,
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    parser.add_argument("--interval", type=str, default=INTERVALS[0])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--reward_shaping", action="store_true", help="Enable reward shaping")
    args = parser.parse_args()

    evaluate_rl(symbols=args.symbols, intervals=[args.interval], episodes=args.episodes, reward_shaping=args.reward_shaping)
