"""
CryptoTradingEnv — Ultimate Gymnasium environment for RL trading.

Features:
  - 15m timeframe specific
  - Continuous action space [-1, 1] for position sizing
  - Reward = PnL − trading fees − variable slippage − funding cost − drawdown penalty
  - funding_rate column is consumed directly from labeled.parquet
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class CryptoTradingEnv(gym.Env):
    """
    Custom Gymnasium environment for cryptocurrency trading via RL.
    """
    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        fee_pct: float = 0.0005,       # 0.05% maker/taker
        base_slippage: float = 0.0002, # base 0.02% per-trade slippage
        max_slippage: float = 0.001,   # max 0.1% slippage (scaled by volume delta)
        max_drawdown_penalty: float = 0.5,
        initial_balance: float = 10_000.0,
    ):
        super(CryptoTradingEnv, self).__init__()

        self.df = df.reset_index(drop=True)
        self.fee_pct = fee_pct
        self.base_slippage = base_slippage
        self.max_slippage = max_slippage
        self.max_drawdown_penalty = max_drawdown_penalty
        self.initial_balance = initial_balance

        # ── Feature engineering ────────────────────────────────────────
        drop_cols = ['timestamp', 'target_3class', 'target_binary', 'target',
                     'funding_rate', 'volume']  # consumed separately below
        self.feature_cols = [c for c in self.df.columns if c not in drop_cols]

        # Fill NaN and clip to prevent inf / -inf in obs
        features_raw = self.df[self.feature_cols].fillna(0.0).values.astype(np.float32)
        self.features = np.clip(features_raw, -1e6, 1e6)

        # Required columns
        self.closes = self.df['close'].values.astype(np.float64)
        self.volumes = self.df['volume'].fillna(0).values.astype(np.float64) if 'volume' in self.df.columns else np.ones(len(self.df))
        self.funding_rates = self.df['funding_rate'].fillna(0.0).values.astype(np.float64) if 'funding_rate' in self.df.columns else np.zeros(len(self.df))

        self.max_steps = len(self.df) - 1

        # ── Spaces ─────────────────────────────────────────────────────
        # Action: continuous [-1, 1] → short to long, 0 = flat
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation: feature vector + [current_position, unrealized_pnl, balance_pct]
        obs_dim = len(self.feature_cols) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._reset_state()

    # ── Helpers ────────────────────────────────────────────────────────

    def _reset_state(self):
        self.current_step = 0
        self.current_position = 0.0
        self.balance = self.initial_balance
        self.peak_balance = self.initial_balance
        self.unrealized_pnl = 0.0

    def _get_obs(self):
        base = self.features[self.current_step]
        extra = np.array([
            self.current_position,
            self.unrealized_pnl / self.initial_balance,   # normalised
            self.balance / self.initial_balance,           # normalised
        ], dtype=np.float32)
        return np.concatenate([base, extra])

    def _variable_slippage(self, step: int, position_change: float) -> float:
        """
        Volume-weighted slippage: larger moves in low-volume candles cost more.
        """
        vol = self.volumes[step]
        avg_vol = np.mean(self.volumes[max(0, step - 20):step + 1]) + 1e-8
        vol_ratio = np.clip(avg_vol / (vol + 1e-8), 1.0, 5.0)  # illiquidity multiplier
        slip = self.base_slippage * vol_ratio * abs(position_change)
        return float(np.clip(slip, 0.0, self.max_slippage))

    # ── Gym API ────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        obs = self._get_obs()
        info = {'balance': self.balance, 'position': self.current_position}
        return obs, info

    def step(self, action):
        action_val = float(np.clip(action, -1.0, 1.0)[0])

        current_close = self.closes[self.current_step]
        next_close = self.closes[self.current_step + 1]
        market_return = (next_close - current_close) / (current_close + 1e-12)

        # ── Transaction costs ─────────────────────────────────────────
        position_change = action_val - self.current_position
        txn_cost = abs(position_change) * self.fee_pct
        slip_cost = self._variable_slippage(self.current_step, position_change)

        # ── Funding cost (8h perpetual funding, applied every candle) ─
        # 15m candles → 32 candles per 8h → divide funding rate by 32
        funding_rate = self.funding_rates[self.current_step]
        funding_cost = abs(action_val) * (funding_rate / 32.0)

        # ── Step P&L ─────────────────────────────────────────────────
        self.current_position = action_val
        self.unrealized_pnl = self.current_position * market_return * self.initial_balance

        step_pnl = (
            self.current_position * market_return * self.initial_balance
            - txn_cost * self.initial_balance
            - slip_cost * self.initial_balance
            - funding_cost * self.initial_balance
        )
        self.balance += step_pnl

        # ── Drawdown penalty ─────────────────────────────────────────
        if self.balance > self.peak_balance:
            self.peak_balance = self.balance
        drawdown = max(0.0, (self.peak_balance - self.balance) / self.initial_balance)
        drawdown_penalty = drawdown * self.max_drawdown_penalty * self.initial_balance

        reward = step_pnl - drawdown_penalty

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = self._get_obs()
        info = {
            'step_pnl': step_pnl,
            'balance': self.balance,
            'position': self.current_position,
            'drawdown': drawdown,
            'txn_cost': txn_cost,
            'slip_cost': slip_cost,
            'funding_cost': funding_cost,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        print(
            f"Step {self.current_step:5d} | "
            f"Pos {self.current_position:+.2f} | "
            f"Balance ${self.balance:,.2f} | "
            f"PnL ${self.balance - self.initial_balance:+,.2f}"
        )
