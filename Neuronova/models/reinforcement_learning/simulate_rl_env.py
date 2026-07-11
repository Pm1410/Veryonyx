"""
RL Execution Environment — MAX PROFIT MODE
=============================================
The RL agent is NOT a predictor. Meta-King predicts direction.
The RL agent decides:
  1. WHETHER to execute the trade (timing gate)
  2. HOW MUCH capital to risk (position sizing)
  3. WHEN to close/reduce (trade management)

Action Space (5 discrete):
  0: HOLD — skip this candle, do nothing
  1: EXECUTE KING'S SIGNAL — open position in King's direction (Kelly-sized)
  2: CLOSE POSITION — exit current trade at market
  3: REDUCE POSITION — cut size by 50%
  4: HOLD IN POSITION — if already in a trade, keep holding (no-op)
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class MultiTFMultiSymbolEnv(gym.Env):
    def __init__(self, df_dict: dict, initial_balance: float = 10000.0,
                 fee: float = 0.0012, tp_pct: float = 0.030, sl_pct: float = 0.014,
                 max_position_pct: float = 0.50, use_encoder: bool = False,
                 encoder=None, device="cpu", max_steps: int = None, **kwargs):
        super().__init__()
        self.df_dict = df_dict
        self.symbols = list(self.df_dict.keys())
        self.timeframes = list(next(iter(self.df_dict.values())).keys())
        self.device = device

        self.initial_balance = initial_balance
        self.fee = fee
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.max_position_pct = max_position_pct
        self.bypass_ppo = kwargs.get("bypass_ppo", True)
        self.max_steps = max_steps
        self.current_step = 0

        # 108-feature observation space (96 SSL + 12 Env State)
        self.agent_obs_dim = 108
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.agent_obs_dim,), dtype=np.float32
        )

        # 5-tier action space
        # 0=DO NOTHING, 1=ENTER LONG, 2=ENTER SHORT, 3=CLOSE POSITION, 4=REDUCE POSITION
        self.action_space = spaces.Discrete(5)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
            
        self.indices = {}
        for k in self.symbols:
            max_idx = len(self.df_dict[k][self.timeframes[0]]) - 1
            if self.max_steps and max_idx > self.max_steps:
                self.indices[k] = np.random.randint(0, max_idx - self.max_steps)
            else:
                self.indices[k] = 0
                
        self.current_step = 0
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.positions = {k: 0 for k in self.symbols}   # -1, 0, 1
        self.position_sizes = {k: 0.0 for k in self.symbols}
        self.entry_prices = {k: 0.0 for k in self.symbols}
        self.hours_in_trade = {k: 0 for k in self.symbols}
        self.consec_losses = 0
        self.peak_equity = self.initial_balance
        self.total_trades = 0
        self.entry_regimes = {k: 0 for k in self.symbols}
        self.max_prices_reached = {k: 0.0 for k in self.symbols}
        self.has_reduced = {k: False for k in self.symbols}
        self.candles_since_last_close = {k: 999 for k in self.symbols}

        obs = self._get_observation(self.symbols[0])
        return obs, {}

    def _get_observation(self, sym):
        idx = self.indices[sym]
        df = self.df_dict[sym][self.timeframes[0]]
        idx = min(idx, len(df) - 1)
        row = df.iloc[idx]

        # Extract 96 SSL features
        ssl_feats = [float(row.get(f"feat_{i}", 0.0)) for i in range(96)]

        # Account state
        pos = float(self.positions[sym])
        entry = self.entry_prices[sym]
        current_price = float(row.get("close", 1.0))

        unrealized_pnl = 0.0
        if pos != 0 and entry > 0:
            unrealized_pnl = pos * (current_price - entry) / entry

        avail_cap = self.balance / max(self.equity, 1e-5)
        margin_usage = sum(self.position_sizes.values()) / max(self.equity, 1e-5)
        drawdown = (self.peak_equity - self.equity) / max(self.peak_equity, 1e-5)

        # Market context
        atr = float(row.get("current_atr", 0.01))
        regime = float(row.get("regime_state", 1.0))
        funding = float(row.get("funding_rate", 0.0001))

        # Dreamer EV gate signal
        imagined_pnl = float(row.get("imagined_pnl", 0.0))

        env_state = [
            pos, unrealized_pnl, avail_cap, float(self.consec_losses),        # Account
            atr, regime, float(self.hours_in_trade[sym]), self.fee, funding,   # Market/cost
            margin_usage, drawdown, imagined_pnl                              # Risk + Dreamer
        ]

        obs = np.array(ssl_feats + env_state, dtype=np.float32)

        return obs

    def step(self, action):
        sym = self.symbols[0]
        df = self.df_dict[sym][self.timeframes[0]]
        idx = self.indices[sym]
        row = df.iloc[idx]
        current_price = float(row.get("close", 1.0))

        pos = self.positions[sym]
        reward = 0.0
        trade_executed = False
        pnl = 0.0

        # Trailing Exit Manager Logic
        if self.bypass_ppo:
            act = 0 # Deprecated, Darwin is independent now.
        else:
            if isinstance(action, dict):
                if sym in action:
                    action = action[sym]
                else:
                    action = list(action.values())[0]

            if isinstance(action, np.ndarray):
                if action.ndim == 0:
                    act = int(action.item())
                else:
                    act = int(action[0])
            elif isinstance(action, list):
                act = int(action[0])
            else:
                act = int(action)
        imagined_pnl = float(row.get("imagined_pnl", 0.0))

        # ── Intra-bar TP/SL check (before agent action) ──────────────────
        if pos == 1:
            sl_price = self.entry_prices[sym] * (1 - self.sl_pct)
            tp_price = self.entry_prices[sym] * (1 + self.tp_pct)
            if row.get("low", current_price) <= sl_price:
                trade_executed = True
                pnl_pct = -self.sl_pct
                trade_profit = self._close_position(sym, pnl_pct)
            elif row.get("high", current_price) >= tp_price:
                trade_executed = True
                pnl_pct = self.tp_pct
                trade_profit = self._close_position(sym, pnl_pct)

        elif pos == -1:
            sl_price = self.entry_prices[sym] * (1 + self.sl_pct)
            tp_price = self.entry_prices[sym] * (1 - self.tp_pct)
            if row.get("high", current_price) >= sl_price:
                trade_executed = True
                pnl_pct = -self.sl_pct
                trade_profit = self._close_position(sym, pnl_pct)
            elif row.get("low", current_price) <= tp_price:
                trade_executed = True
                pnl_pct = self.tp_pct
                trade_profit = self._close_position(sym, pnl_pct)

        # ── Agent actions (only if TP/SL didn't already fire) ────────────
        if not trade_executed:
            
            # Action Masking: Force logical consistency
            if pos == 0:
                if act in [3, 4]: 
                    act = 0  # Cannot close/reduce if flat
            else:
                if act in [1, 2]:
                    act = 0  # Cannot open if already in position

            if act == 1 and pos == 0:
                # ENTER LONG
                self._open_position(sym, 1, row, current_price)

            elif act == 2 and pos == 0:
                # ENTER SHORT
                self._open_position(sym, -1, row, current_price)

            elif act == 3 and pos != 0:
                # CLOSE POSITION
                pnl_pct = pos * (current_price - self.entry_prices[sym]) / self.entry_prices[sym]
                trade_executed = True
                trade_profit = self._close_position(sym, pnl_pct)

            elif act == 4 and pos != 0:
                # REDUCE 50%
                pnl_pct = pos * (current_price - self.entry_prices[sym]) / self.entry_prices[sym]
                if self.position_sizes[sym] < (self.initial_balance * 0.05):
                    # Position too small, just close it entirely
                    trade_executed = True
                    trade_profit = self._close_position(sym, pnl_pct)
                else:
                    trade_executed = True
                    half_size = self.position_sizes[sym] * 0.5
                    net_pnl_pct = pnl_pct - self.fee
                    trade_profit = half_size * net_pnl_pct
                    self.balance += half_size + trade_profit
                    self.position_sizes[sym] -= half_size

        # ── Compute reward — PURE PROFIT MAXIMIZATION ────────────────────
        # Update equity with unrealized PnL
        unrealized = 0.0
        if self.positions[sym] != 0 and self.entry_prices[sym] > 0:
            unrealized = self.positions[sym] * (current_price - self.entry_prices[sym]) / self.entry_prices[sym]
            unrealized *= self.position_sizes[sym]
        
        self.equity = self.balance + unrealized + sum(
            self.position_sizes[s] for s in self.symbols if s != sym and self.positions[s] != 0
        )

        if self.equity > self.peak_equity:
            self.peak_equity = self.equity

        if trade_executed:
            if trade_profit < 0:
                self.consec_losses += 1
            else:
                self.consec_losses = 0

            # MAX PROFIT reward: reward is exactly the dollar profit/loss scaled down slightly
            # Big wins get amplified, losses get standard penalty
            if trade_profit > 0:
                reward = (trade_profit / self.initial_balance) * 100.0  # e.g., $100 profit -> +1.0 reward
            else:
                reward = (trade_profit / self.initial_balance) * 50.0  # e.g., $100 loss -> -0.5 reward

        else:
            # OPPORTUNITY COST: penalize holding flat to encourage finding trades
            if pos == 0:
                reward = -0.0001
            else:
                reward = 0.0

        # Advance
        self.indices[sym] += 1
        self.current_step += 1
        
        done = self.indices[sym] >= len(df) - 1
        if self.max_steps and self.current_step >= self.max_steps:
            done = True

        obs = self._get_observation(sym)
        info = {
            "trade_executed": trade_executed,
            "trade_profit": trade_profit if trade_executed else 0.0,
            "pnl": pnl
        }
        return obs, reward, done, False, info

    def _open_position(self, sym, direction, row, current_price):
        """Open a position in King's direction with aggressive Kelly sizing."""
        self.positions[sym] = direction
        self.entry_prices[sym] = current_price
        self.entry_regimes[sym] = int(row.get("regime_state", 1.0))
        self.max_prices_reached[sym] = current_price
        self.has_reduced[sym] = False

        # Fixed Kelly Criterion position sizing since Darwin acts independently
        p_win = 0.55
        rr = self.tp_pct / self.sl_pct if self.sl_pct > 0 else 3.0
        kelly = (p_win * rr - (1 - p_win)) / rr
        kelly_clipped = np.clip(kelly, 0.05, self.max_position_pct)  # Min 5%, max 50%

        self.position_sizes[sym] = self.equity * kelly_clipped
        self.balance -= self.position_sizes[sym]
        self.total_trades += 1

    def _get_price(self, sym):
        df = self.df_dict[sym][self.timeframes[0]]
        idx = self.indices[sym]
        row = df.iloc[idx]
        return float(row.get("close", 1.0))

    def _close_position(self, sym, pnl_pct):
        """Close position and return capital to balance."""
        net_pnl_pct = pnl_pct - self.fee
        trade_profit = self.position_sizes[sym] * net_pnl_pct
        self.balance += self.position_sizes[sym] + trade_profit
        self.positions[sym] = 0
        self.position_sizes[sym] = 0.0
        self.entry_prices[sym] = 0.0
        self.hours_in_trade[sym] = 0
        self.candles_since_last_close[sym] = 0
        return trade_profit
