"""
train_ppo_agent.py — Train a separate PPO RL agent for each symbol on 15m data.

Saves to:  models/trained/Global/rl/{SYMBOL}_15m_ppo.zip
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd

# SB3 warns that MlpPolicy "is primarily intended for CPU" — we intentionally use CUDA
warnings.filterwarnings("ignore", message=".*MlpPolicy.*GPU.*", category=UserWarning)

# ── Path setup ───────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NEURONOVA_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
sys.path.insert(0, SCRIPT_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.monitor import Monitor

from trading_env import CryptoTradingEnv

# ── Constants ─────────────────────────────────────────────────────────────────
SYMBOLS      = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']
TIMEFRAME    = '15m'
TOTAL_TS     = 500_000       # timesteps per symbol
EVAL_FREQ    = 20_000
PATIENCE     = 5             # no-improvement patience for early-stop callback
VAL_FRACTION = 0.15          # last 15% of data kept for evaluation




def make_env(df: pd.DataFrame, **env_kwargs):
    def _init():
        env = CryptoTradingEnv(df, **env_kwargs)
        return Monitor(env)
    return _init


def load_data(symbol: str) -> pd.DataFrame:
    path = os.path.join(NEURONOVA_ROOT, 'data', symbol, TIMEFRAME, 'labeled.parquet')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data not found: {path}")
    df = pd.read_parquet(path)
    
    # Ingest Meta-King consensus signal as features
    meta_path = os.path.join(NEURONOVA_ROOT, 'data', 'processed', symbol, TIMEFRAME, 'soft_preds', 'king_meta_oof.parquet')
    if os.path.exists(meta_path):
        meta_df = pd.read_parquet(meta_path)
        if 'timestamp' in meta_df.columns:
            meta_df['timestamp'] = pd.to_datetime(meta_df['timestamp'])
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                # Deduplicate to prevent key duplication on merge
                meta_df = meta_df.drop_duplicates(subset=['timestamp'])
                # Select only the relevant probability columns and timestamp
                meta_df = meta_df[['timestamp', 'prob_down', 'prob_neutral', 'prob_up']]
                # Rename to distinguish
                meta_df = meta_df.rename(columns={
                    'prob_down': 'meta_king_prob_down',
                    'prob_neutral': 'meta_king_prob_neutral',
                    'prob_up': 'meta_king_prob_up'
                })
                df = df.merge(meta_df, on='timestamp', how='left')
                print(f"  🧠 Successfully merged Meta-King consensus signal features into PPO observation space!")
    else:
        print(f"  ⚠️ Meta-King consensus predictions not found at {meta_path}. Continuing without Meta-King features.")
        
    df = df.dropna(subset=['close']).reset_index(drop=True)
    print(f"  Loaded {len(df):,} rows for {symbol}")
    return df


def train_symbol(symbol: str, args):
    print(f"\n{'='*60}")
    print(f"  Training PPO agent for {symbol} ({TIMEFRAME})")
    print(f"{'='*60}")

    df = load_data(symbol)

    MODEL_OUT_DIR = os.path.join(NEURONOVA_ROOT, 'models', 'trained', 'Assets', symbol, TIMEFRAME, 'Reinforcement Learning', 'ppo_agent')
    os.makedirs(MODEL_OUT_DIR, exist_ok=True)

    # Train / eval split (time-aware — no shuffle)
    split_idx = int(len(df) * (1 - VAL_FRACTION))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    eval_df  = df.iloc[split_idx:].reset_index(drop=True)

    env_kwargs = dict(
        fee_pct=0.0005,
        base_slippage=0.0002,
        max_slippage=0.001,
        max_drawdown_penalty=0.5,
        initial_balance=10_000.0,
    )

    train_env = DummyVecEnv([make_env(train_df, **env_kwargs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env(eval_df, **env_kwargs)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0,
                             training=False)

    best_model_path = os.path.join(MODEL_OUT_DIR, f'{symbol}_{TIMEFRAME}_ppo_best')
    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=PATIENCE, min_evals=5, verbose=1
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_path,
        log_path=os.path.join(MODEL_OUT_DIR, f'{symbol}_logs'),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        callback_after_eval=stop_callback,
        verbose=1,
    )

    # PPO with a larger MLP policy for tabular financial features
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=os.path.join(MODEL_OUT_DIR, f'{symbol}_tb'),
        device='cuda',
    )

    model.learn(total_timesteps=TOTAL_TS, callback=eval_callback)

    # Save final model + VecNormalize stats
    final_path = os.path.join(MODEL_OUT_DIR, f'{symbol}_{TIMEFRAME}_ppo')
    model.save(final_path)
    stats_path = os.path.join(MODEL_OUT_DIR, f'{symbol}_{TIMEFRAME}_vecnorm.pkl')
    train_env.save(stats_path)

    print(f"\n✅ {symbol} PPO saved:")
    print(f"   Model:   {final_path}.zip")
    print(f"   VecNorm: {stats_path}")

    return model, train_env


def main():
    parser = argparse.ArgumentParser(description='Train PPO RL agents for crypto trading')
    parser.add_argument('--symbol', type=str, default=None,
                        help='Single symbol to train (e.g. BTCUSDT). Trains all if omitted.')
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else SYMBOLS

    for sym in symbols:
        try:
            train_symbol(sym, args)
        except FileNotFoundError as e:
            print(f"⚠ Skipping {sym}: {e}")

    print("\n🏁  All RL training complete.")
    


if __name__ == '__main__':
    main()
