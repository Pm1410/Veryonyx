# ✅ UPDATED BACKTEST SCRIPT FOR DARWIN DREAMER AGENTS — MEC Ready Output

import os
import sys
import torch
import pandas as pd
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv
from utils.logger import info
from models.dreamer.dreamer_ppo import DreamerPPOPolicy
from models.ssl_encoder import load_ssl_encoder

# ========== Paths ==========
ROOT = "Neuronova"
AGENT_DIR = os.path.join(ROOT, "models_trained")
PRED_PATH = os.path.join(ROOT, "prediction")
PRICE_PATH = os.path.join(ROOT, "data")
SAVE_PNL_PATH = os.path.join(ROOT, "reporting/pnl_classification.csv")
os.makedirs(os.path.dirname(SAVE_PNL_PATH), exist_ok=True)

# ========== Hyperparameters ==========
ENTRY_DELAY = 1
HOLD_PERIOD = 10
FEE = 0.001
MIN_PROFIT = 0.002
ENC_MODEL_DIM = 64
ENC_NHEAD = 4
ENC_NUM_LAYERS = 2
ENC_LATENT_DIM = 22
SSL_ENCODER_DIR = os.path.join(ROOT, "models/trained/ssl")

# ========== Env Loader ==========
def load_env_from_config(config, symbol, interval):
    symbol_data_path = os.path.join(PRICE_PATH, symbol, interval, "labeled.parquet")
    if not os.path.exists(symbol_data_path):
        raise FileNotFoundError(f"❌ Data file not found: {symbol_data_path}")

    df = pd.read_parquet(symbol_data_path).reset_index(drop=True)
    df_dict = {symbol: {interval: df}}
    return MultiTFMultiSymbolEnv(df_dict=df_dict, action_mode=config.get("action_mode", "trinary"))

# ========== Config Loader ==========
def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

# ========== Predict and Save ==========
def predict_and_save(agent_id):
    agent_path = os.path.join(AGENT_DIR, agent_id)
    config_path = os.path.join(agent_path, "config.yaml")
    policy_path = os.path.join(agent_path, "ppo_policy.pth")

    if not os.path.exists(config_path) or not os.path.exists(policy_path):
        info(f"❌ Skipping {agent_id}: missing config or policy")
        return None

    config = load_config(config_path)
    symbol_timeframes = config.get("data", {}).get("symbol_timeframes", {})
    if not symbol_timeframes:
        raise ValueError(f"❌ No symbol_timeframes in config for agent {agent_id}")

    symbol = list(symbol_timeframes.keys())[0]
    interval = symbol_timeframes[symbol][0]

    output_dir = os.path.join(PRED_PATH, f"{symbol}_{interval}")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{agent_id}_dreamer.csv")

    env = load_env_from_config(config, symbol, interval)
    obs, _ = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    # Load SSL encoder
    encoder_path = os.path.join(SSL_ENCODER_DIR, f"{symbol}_{interval}_encoder.pth")
    encoder = load_ssl_encoder(
        encoder_path,
        input_dim=232,
        model_dim=ENC_MODEL_DIM,
        nhead=ENC_NHEAD,
        num_layers=ENC_NUM_LAYERS,
        latent_dim=ENC_LATENT_DIM,
        device="cuda"
    )
    encoder.eval()

    # Load PPO policy
    policy = DreamerPPOPolicy(obs_dim=ENC_LATENT_DIM, action_dim=3).to("cuda")
    state_dict = torch.load(policy_path, map_location="cuda")
    policy.load_state_dict(state_dict)
    policy.eval()

    predictions = []
    done, step = False, 0

    while not done:
        obs_array = np.asarray(obs, dtype=np.float32)
        latent_input = False

        # --- Handle all possible obs shapes ---

        # Latent vector only
        if obs_array.ndim == 1 and obs_array.size == ENC_LATENT_DIM:
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32).unsqueeze(0).to("cuda")
            latent_input = True

        # Latent sequence
        elif obs_array.ndim == 2 and obs_array.shape[1] == ENC_LATENT_DIM:
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32).unsqueeze(0).to("cuda")
            latent_input = True

        # Raw single vector
        elif obs_array.ndim == 1 and obs_array.size == 232:
            obs_array = obs_array.reshape(1, 232)
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32).unsqueeze(0).to("cuda")
            latent_input = False

        # Raw sequence
        elif obs_array.ndim == 2 and obs_array.shape[1] == 232:
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32).unsqueeze(0).to("cuda")
            latent_input = False

        # Flattened long raw sequence (like 7350,)
        elif obs_array.ndim == 1 and obs_array.size % 232 == 0:
            T = obs_array.size // 232
            obs_array = obs_array.reshape(T, 232)
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32).unsqueeze(0).to("cuda")
            latent_input = False

        else:
            raise ValueError(f"Unhandled obs shape: {obs_array.shape}")

        # --- Encode if raw ---
        with torch.no_grad():
            if not latent_input:
                latent_seq = encoder(obs_tensor)        # (1, T, latent_dim)
                latent = latent_seq[:, -1, :]           # take last latent
            else:
                latent = obs_tensor if obs_tensor.ndim == 2 else obs_tensor.unsqueeze(0)

            logits = policy(latent.to("cuda"))
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            pred_class = int(np.argmax(probs))
            confidence = float(np.max(probs))

        # Step env
        next_obs, reward, done, _ = env.step(pred_class)
        predictions.append({
            "prob_down": probs[0],
            "prob_neutral": probs[1],
            "prob_up": probs[2],
            "pred": pred_class,
            "confidence": confidence,
            "timestamp": env.current_time_str()
        })

        obs = next_obs
        step += 1
        if step > 10000:
            break

    # Save MEC-ready CSV
    pd.DataFrame(predictions)[
        ["prob_down", "prob_neutral", "prob_up", "pred", "confidence", "timestamp"]
    ].to_csv(output_path, index=False)
    info(f"📈 MEC Prediction saved for {agent_id} → {output_path}")
    return symbol, interval, output_path, agent_id


# ========== Load Price CSV ==========
def load_prices(symbol, interval):
    path = os.path.join(PRICE_PATH, symbol, interval, "labeled.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Price file missing: {path}")
    df = pd.read_parquet(path)
    return df.set_index("timestamp")

# ========== Simulate Trades ==========
def simulate_dreamer_trades(price_df, pred_df, stop_loss=0.02, take_profit=0.04):
    pred_df = pred_df.copy()
    pred_df["pred"] = pred_df["pred"].astype(int)

    joined = price_df.join(pred_df[["pred"]], how="inner").dropna()

    balance = 1000
    equity_curve, trades, signals = [], [], []

    for i in range(len(joined) - ENTRY_DELAY - 1):
        act = joined.iloc[i]["pred"]
        entry_price = joined.iloc[i + ENTRY_DELAY]["close"]

        if act in (0, 2):  # 0=down(short), 2=up(long)
            direction = 1 if act == 2 else -1
            exit_flag = False
            for h in range(1, HOLD_PERIOD + 1):
                current_price = joined.iloc[i + ENTRY_DELAY + h]["close"]
                pnl = direction * ((current_price - entry_price) / entry_price)
                if pnl <= -stop_loss or pnl >= take_profit:
                    exit_flag = True
                    break
            exit_price = joined.iloc[i + ENTRY_DELAY + h]["close"] if exit_flag else joined.iloc[i + ENTRY_DELAY + HOLD_PERIOD]["close"]
            pnl = direction * ((exit_price - entry_price) / entry_price) - FEE
            balance *= (1 + pnl)
            trades.append(pnl)
            signals.append("long" if direction == 1 else "short")
        else:
            trades.append(0)
            signals.append("hold")

        equity_curve.append(balance)

    nonzero_trades = [t for t in trades if t != 0]
    winrate = np.mean([1 if t > MIN_PROFIT else 0 for t in nonzero_trades]) if nonzero_trades else 0.0

    return {
        "equity_curve": equity_curve,
        "final_balance": balance,
        "return_pct": (balance - 1000) / 1000 * 100,
        "num_trades": len(nonzero_trades),
        "winrate": winrate,
        "drawdown": max_drawdown(equity_curve),
        "sharpe": sharpe_ratio(equity_curve),
        "profit_factor": profit_factor(nonzero_trades),
        "signal_counts": pd.Series(signals).value_counts()
    }

def sharpe_ratio(curve):
    rets = np.diff(curve) / curve[:-1]
    return 0 if rets.std() == 0 else np.sqrt(252) * rets.mean() / rets.std()

def profit_factor(trades):
    gains = sum(t for t in trades if t > 0)
    losses = sum(-t for t in trades if t < 0)
    return gains / losses if losses != 0 else np.inf

def max_drawdown(curve):
    peak = -np.inf
    drawdowns = []
    for value in curve:
        if value > peak:
            peak = value
        drawdowns.append((peak - value) / peak)
    return max(drawdowns) if drawdowns else 0.0

# ========== MAIN ==========
if __name__ == "__main__":
    all_agents = sorted(os.listdir(AGENT_DIR))
    records = []

    for agent_id in all_agents:
        result = predict_and_save(agent_id)
        if result is None:
            continue

        symbol, interval, pred_path, agent_name = result
        try:
            price_df = load_prices(symbol, interval)
            pred_df = pd.read_csv(pred_path, parse_dates=["timestamp"]).set_index("timestamp")
            stats = simulate_dreamer_trades(price_df, pred_df)

            print(f"\n📊 Backtest: {agent_name} | {symbol} {interval}")
            print(f"Return: {stats['return_pct']:.2f}% | Final: ${stats['final_balance']:.2f} | "
                  f"Trades: {stats['num_trades']} | Winrate: {stats['winrate']*100:.2f}% | "
                  f"Drawdown: {stats['drawdown']*100:.2f}% | Sharpe: {stats['sharpe']:.2f} | PF: {stats['profit_factor']:.2f}")
            print(f"Signal Counts:\n{stats['signal_counts']}")

            records.append({
                "agent": agent_name,
                "symbol": symbol,
                "interval": interval,
                "return_pct": round(stats["return_pct"], 2),
                "final_balance": round(stats["final_balance"], 2),
                "winrate": round(stats["winrate"] * 100, 2),
                "num_trades": stats["num_trades"],
                "drawdown": round(stats["drawdown"] * 100, 2),
                "sharpe": round(stats["sharpe"], 3),
                "profit_factor": round(stats["profit_factor"], 3),
                "long_signals": stats["signal_counts"].get("long", 0),
                "short_signals": stats["signal_counts"].get("short", 0),
                "hold_signals": stats["signal_counts"].get("hold", 0),
            })

        except Exception as e:
            info(f"❌ Backtest failed for {agent_id}: {e}")

    if records:
        pd.DataFrame(records).to_csv(SAVE_PNL_PATH, index=False)
        print(f"\n✅ Summary saved to {SAVE_PNL_PATH}")
    else:
        print("⚠️ No valid backtest results found.")
