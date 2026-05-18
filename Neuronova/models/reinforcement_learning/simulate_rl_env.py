import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import torch
import yaml
from models.dreamer.reward_shaper import RewardShaper


class MultiTFMultiSymbolEnv(gym.Env):
    def __init__(self, df_dict: dict, initial_balance: float = 1000.0, slippage: float = 0.001,
                 fee: float = 0.001, hold_penalty: float = -0.001, tp_pct: float = 0.01,
                 sl_pct: float = 0.005, real_data_path: str = None, inference_mode: bool = False,
                 use_encoder: bool = False, encoder: torch.nn.Module = None,encoder_dict: torch.nn.Module = None,device: str = "cpu",
                 imagined_data_path: str = None,imagined_data: dict=None, max_steps: int = 5000, reward_shaping: bool = False,
                 obs_len: int = 32, fusion_mode: bool = True,  # 🧠 AGI PATCH — enable fusion by default
                 **kwargs):
        super().__init__()

        self.df_dict = {}
        self.synthetic = False
        self.imagined_df_dict = {}   # 🧠 AGI PATCH — store imagined data too
        self.fusion_mode = fusion_mode
        self.obs_len = obs_len
        
        # --- Load real/encoded indicator data ---
        for sym, tf_map in df_dict.items():
            self.df_dict[sym] = {}
            for tf, df in tf_map.items():
                if isinstance(df, pd.DataFrame):
                    if 'confidence' in df.columns:
                        df = df.drop(columns=['confidence'])
                    arr = df.astype(np.float32).values
                    self.df_dict[sym][tf] = arr
                elif isinstance(df, np.ndarray):
                    if df.shape[1] == 23:
                        df = df[:, :-1]
                    self.df_dict[sym][tf] = df.astype(np.float32)
                else:
                    raise ValueError(f"Unsupported data type for {sym}-{tf}: {type(df)}")

        self.symbols = list(self.df_dict.keys())
        self.timeframes = list(next(iter(self.df_dict.values())).keys())
        self.num_timeframes = len(self.timeframes)

        self.has_imagination = False
        if imagined_data:   # <-- New block
            self.imagined_df_dict = imagined_data
            self.has_imagination = True
            print(f"[🧠 AGI] Using preloaded imagined latents — {len(imagined_data)} symbols")

        # 🧠 AGI PATCH — Load imagined latents if provided
        if imagined_data_path is not None:
            try:
                imagined_df = pd.read_parquet(imagined_data_path).astype(np.float32).values
                # shape: [N, latent_dim], assume same across symbols
                for sym in self.symbols:
                    self.imagined_df_dict[sym] = {}
                    for tf in self.timeframes:
                        self.imagined_df_dict[sym][tf] = imagined_df.copy()
                self.has_imagination = True
                print(f"[🧠 AGI] Loaded imagined latents from {imagined_data_path} — shape {imagined_df.shape}")
            except Exception as e:
                print(f"[⚠️ AGI] Failed to load imagined latents: {e}")
                self.has_imagination = False
        else:
            self.has_imagination = False

        self.initial_balance = initial_balance
        self.slippage = slippage
        self.fee = fee
        self.hold_penalty = hold_penalty
        self.reward_shaping = reward_shaping
        self.real_data_path = real_data_path
        self.inference_mode = inference_mode
        self.use_encoder = use_encoder
        self.encoder = encoder
        self.encoder_dict = encoder_dict

        self.device = device
        self._load_reward_weights()
        try:
            import yaml
            reward_config_path = "Neuronova/config/best_reward_config.yaml"
            reward_config = yaml.safe_load(open(reward_config_path, "r"))
        except Exception as e:
            print(f"[WARN] Could not load reward config YAML: {e}")
            reward_config = {}

        self.reward_shaper = RewardShaper(self.reward_weights, reward_config)


        # 🧠 Adjust observation dim if fusing both sources
        self.agent_obs_dim = self._calculate_obs_dim()
        if self.fusion_mode and self.has_imagination:
            self.agent_obs_dim *= 2  # because we add imagined vector

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.agent_obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        # misc
        self.hold_penalty = hold_penalty
        self.fee = fee
        self.slippage = slippage



    def _calculate_obs_dim(self):
        first_sym = self.symbols[0]
        first_tf = self.timeframes[0]
        return self.df_dict[first_sym][first_tf].shape[1] * self.num_timeframes


    def get_agent_ids(self):
        return self.symbols

    def reset(self, seed=None, options=None):
    # Ensure all dataframes are properly loaded
        for sym in self.symbols:
            for tf in self.timeframes:
                df = self.df_dict.get(sym, {}).get(tf, None)
                if isinstance(df, list):  # 👈 Convert list to DataFrame
                    self.df_dict[sym][tf] = pd.DataFrame(df)
                elif isinstance(df, dict):  # 👈 Convert dict to DataFrame
                    self.df_dict[sym][tf] = pd.DataFrame.from_dict(df)

        super().reset(seed=seed)
        self.current_step = self.obs_len  # ✅ Fix for 0-obs window
        self.symbol_timeframes = self.symbols
        self.indices = {k: 0 for k in self.symbols}
        self.equity = {k: self.initial_balance for k in self.symbols}
        self.position = {k: 0 for k in self.symbols}
        self.initial_equity = {k: None for k in self.symbols}
        self.entry_price = {k: 0 for k in self.symbols}
        self.balance = self.initial_balance
        self.positions = {sym: 0 for sym in self.symbols}
        self.entry_prices = {sym: 0.0 for sym in self.symbols}
        self.price_history = {sym: [] for sym in self.symbols}
        self.current_idx = {sym: {tf: 0 for tf in self.timeframes} for sym in self.symbols}
        self.trade_log = []

        obs = self._get_initial_observation(self.symbols[0])

        self.prev_action = {}
        self.real_closes = []

        obs = np.concatenate(
    [
        self._get_window_observation(
            sym,
            self.df_dict[sym][self.timeframes[0]], 0,
            self.imagined_df_dict[sym][self.timeframes[0]] if self.has_imagination else None
        )
        for sym in self.symbols
    ],
    axis=0


        ).astype(np.float32)
        return obs.reshape(1, -1), {}





    def _get_price(self, sym):
        try:
            idx = self.current_idx[sym][self.timeframes[0]]
            df = self.df_dict[sym][self.timeframes[0]]
            idx = min(idx, len(df) - 1)
            price = df.iloc[idx].get("mid_price_volatility", 1.0)
            if not np.isfinite(price) or price <= 0:
                raise ValueError("Invalid price")
            return max(0.01, price * (1 + self.slippage * np.random.randn()))
        except Exception as e:
            print(f"[❌ get_price ERROR] {sym}: {e}")
            return 1.0

    def _get_observation(self, sym):
        # 🎯 Already encoded → just grab row from stored np.array
        obs_parts = []
        for tf in self.timeframes:
            arr = self.df_dict[sym][tf]
            idx = self.current_idx[sym][tf]
            idx = min(idx, len(arr) - 1)
            obs_parts.append(arr[idx])
        return np.concatenate(obs_parts).astype(np.float32)
    def step(self, action):
        self.current_step += 1
        self.done = False
        self.rewards = []
        self.infos = []

        obs_dict = {}
        action_log = []

        for key in self.symbols:
            idx = self.symbol_timeframes.index(key) if key in self.symbol_timeframes else 0
            if isinstance(action, dict):
                act = action.get(key, 2)  # Default to HOLD (2) if symbol not present
            elif isinstance(action, (list, tuple)):
                act = action[idx]
            else:
                act = action
            action_log.append((key, act))

            current_index = self.indices[key]
            tf = self.timeframes[0]
            df = self.df_dict[key][tf]

            if self.initial_equity[key] is None:
                self.initial_equity[key] = self.equity[key]

            # === 💰 Reward logic starts here ===
            current_price = df.iloc[current_index]["close"]
            prev_price = df.iloc[current_index - 1]["close"] if current_index > 0 else current_price
            price_change = current_price - prev_price
            # print(f"[DEBUG][STEP] Symbol: {key} | Step idx: {current_index} | Current Price: {current_price} | Prev Price: {prev_price} | Price Change: {price_change}")

            # Assume self.position[key] exists per symbol (you can init it elsewhere)
            pos = self.positions.get(key, 0)  # 1 = LONG, -1 = SHORT, 0 = flat

            # Update position state (BUY/SELL/HOLD)
            if act == 0:      # BUY
                self.positions[key] = 1
            elif act == 1:    # SELL
                self.positions[key] = -1
            else:             # HOLD
                pass  # keep previous

            # Reward logic
           # Get profit from price movement
            profit = 0
            if pos == 1:  # Long
                profit = price_change * self.reward_shaper.reward_profit if price_change > 0 else -abs(price_change) * self.reward_shaper.penalty_loss

            elif pos == -1:  # Short
                profit = -price_change * self.reward_shaper.reward_profit if price_change < 0 else -abs(price_change) * self.reward_shaper.penalty_loss
            else:
                reward = -0.001
# Use Optuna-based reward shaping
            reward = self._compute_individual_reward(
        act=act,
        prev_act=self.prev_action.get(key, None),
        pos=pos,
        price_change=price_change,
        profit=profit
        )


            info = {
    "symbol": key,
    "action": act,
    "prev_action": self.prev_action.get(key, None),
    "position": pos,
    "close": current_price,  # Add this line to include valid price
    "price_change": price_change,
    "profit": reward if reward > 0 else 0.0,
    "loss": -reward if reward < 0 else 0.0,
    "reward": reward
}
            self.rewards.append(reward)
            self.infos.append(info)

            obs = self._get_observation(key)
            obs_dict[key] = obs
            self.indices[key] += 1


            self.done = any(
            self.indices[k] >= len(self.df_dict[k][self.timeframes[0]]) - 1
            for k in self.df_dict
        )

        final_reward = self._compute_reward(self.rewards, self.infos)

        self.prev_action[key] = act

        if not self.synthetic:
            for symbol in self.symbols:
                try:
                    current_close = self.real_dfs[symbol].iloc[self.current_step[symbol]]["close"]
                    self.real_closes.append(float(current_close))
                    

                except Exception as e:
                    pass  
        final_obs = np.concatenate(
            [
                self._get_window_observation(
                    sym,
            self.df_dict[sym][self.timeframes[0]], self.indices[sym],
            self.imagined_df_dict[sym][self.timeframes[0]] if self.has_imagination else None
                )
                for sym in self.symbols
            ],
            axis=0
        ).astype(np.float32)

        final_obs = final_obs.reshape(1, -1)
        return final_obs, final_reward, self.done, False, {}

    def _execute_trade(self, df, key, action, step):
        info = {}
        price = df.iloc[step]["close"]
        equity = self.equity[key]
        position = self.position[key]

        reward = 0.0

        # Execute action
        if action == 0:  # Buy
            if position == 0:
                self.entry_price[key] = price
                self.position[key] = 1
                info["position_opened"] = price
        elif action == 1:  # Sell
            if position == 1:
                profit = (price - self.entry_price[key]) / self.entry_price[key]
                reward = profit
                self.equity[key] *= (1 + profit)
                self.position[key] = 0
                self.entry_price[key] = 0
                info["position_closed"] = price
                info["profit_pct"] = profit
        else:  # Hold
            reward = 0.0

        info["action"] = action
        info["price"] = price
        info["equity"] = self.equity[key]
        info["position"] = self.position[key]
        price = df.iloc[step].get("close", None)
        if price is None or not np.isfinite(price) or price <= 0:
            price = df.iloc[step].get("mid_price_volatility", 1.0)

        return reward, info

    def _compute_reward(self, rewards, infos):
        if not self.reward_shaping:
            return np.mean(rewards)

        weights = self.reward_weights
        shaped_rewards = []

        for r, info in zip(rewards, infos):
            symbol = info.get("symbol", "unknown")
            action = info.get("action", None)
            prev_action = info.get("prev_action", None)
            profit = info.get("profit", 0.0)
            loss = info.get("loss", 0.0)

            shaped = 0.0

            # Action-specific rewards
            if action == 2:
                shaped += weights.get("reward_buy", 0.0)
            elif action == 0:
                shaped += weights.get("reward_sell", 0.0)
            elif action == 1:
                shaped += weights.get("reward_hold", 0.0)

            # Penalty for action flip
            if prev_action is not None and action != prev_action:
                shaped -= weights.get("penalty_action_flip", 0.0)

            # Profit/loss shaping
            shaped += weights.get("reward_profit", 0.0) * profit
            shaped -= weights.get("penalty_loss", 0.0) * loss

            # Final reward scaled
            shaped *= weights.get("reward_scale", 0.00001)

            shaped_rewards.append(shaped)

        return np.mean(shaped_rewards)



    def _compute_drawdown(self, symbol):
        eq = self.equity.get(symbol, 1.0)
        peak = self.initial_equity.get(symbol, 1.0)
        if eq > peak:
            self.initial_equity[symbol] = eq  # update peak
            peak = eq
        return (peak - eq) / peak if peak > 0 else 0.0

    def _compute_sharpe(self, symbol):
        # Placeholder: can compute Sharpe over equity time-series
        return 0.0
    
    def _get_initial_observation(self, sym):
        df = self.df_dict[sym][self.timeframes[0]]  # use the first timeframe
        return self._get_window_observation(
    sym,
    df,
    self.current_step,
    self.imagined_df_dict[sym][self.timeframes[0]] if self.has_imagination else None
)
    def _get_window_observation(self, sym, df, step, imagined_df=None):
        if isinstance(df, pd.DataFrame):
            data = df.select_dtypes(include=[np.number]).values
        else:
            data = df

        if data.shape[1] == 22:
            idx = min(step, len(data) - 1)
            real_obs = data[idx].astype(np.float32)
        else:
            if step < self.obs_len:
                padding = np.zeros((self.obs_len - step, data.shape[1]), dtype=np.float32)
                real_obs = np.concatenate([padding, data[:step]], axis=0)
            else:
                real_obs = data[step - self.obs_len:step]
            real_obs = real_obs.astype(np.float32).flatten()

        # Encode if raw 232
        if self.use_encoder and real_obs.shape[-1] == 232:
            enc = self.encoder_dict.get(sym, None) if self.encoder_dict else self.encoder
            if enc:
                with torch.no_grad():
                    obs_tensor = torch.tensor(real_obs, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
                    real_obs = enc(obs_tensor).squeeze(0).squeeze(0).cpu().numpy()
    
        # Fusion after encoding
        if self.fusion_mode and imagined_df is not None:
            imagined_obs = imagined_df[min(step, len(imagined_df) - 1)].astype(np.float32)
            return np.concatenate([real_obs, imagined_obs], axis=-1)

        return real_obs


    def _format_obs(self, obs_dict):
        # Convert dict of {symbol_TF: obs} into flat array
        obs_list = []
        for k in self.symbol_timeframes:
            v = obs_dict[k]
            if isinstance(v, list):
                v = np.array(v)
            if isinstance(v, pd.DataFrame):
                v = v.values
            obs_list.append(v)

        return np.concatenate(obs_list, axis=-1).flatten()

    
    def _load_reward_weights(self):
        try:
            data = yaml.safe_load(open("Neuronova/config/best_reward_config.yaml"))
        # HERE’S THE PATCH → flatten it
            self.reward_weights = data.get("reward_shaper", {})  
        except Exception as e:
            print(f"[WARN] Failed to load reward weights: {e}")
            self.reward_weights = {}


    def _compute_individual_reward(self, act, prev_act, pos, price_change, profit):
        weights = self.reward_weights
        loss = -profit if profit < 0 else 0.0
        profit = profit if profit > 0 else 0.0

        shaped = 0.0

        if act == 2:  # BUY
            shaped += weights.get("reward_buy", 0.0)
        elif act == 0:  # SELL
            shaped += weights.get("reward_sell", 0.0)
        elif act == 1:  # HOLD
            shaped += weights.get("reward_hold", 0.0)

        if prev_act is not None and act != prev_act:
            shaped -= weights.get("penalty_action_flip", 0.0)

        if profit > 0:
            shaped += weights.get("reward_profit", 0.0) * profit
        if loss > 0:
            shaped -= weights.get("penalty_loss", 0.0) * loss

        shaped *= weights.get("reward_scale", 0.00001)


        return np.float32(shaped)


    def get_real_close_prices(self):
        return self.real_closes
