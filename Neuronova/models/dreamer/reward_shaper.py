import torch
import numpy as np
from typing import Callable, Optional, Dict

ACTION_LABELS = {0: "SELL", 1: "HOLD", 2: "BUY"}

class RewardShaper:
    def __init__(self, config: Dict,reward_config:Dict, symbol: Optional[str] = None):
        # print("[✅ RewardShaper Init] Loaded reward weights:")
        

        weights = config.get("reward_weights", config)
        reward = reward_config.get("reward_shaper", {})

        self.alpha = weights.get("alpha", 1.0)
        self.beta = weights.get("beta", 0.005)
        self.gamma = weights.get("gamma", 1.0)

        self.entropy_type = config.get("entropy_type", "squared")
        self.introspect = config.get("introspect", False)
        self.symbol = symbol

        self.use_entropy_bonus = config.get("use_entropy_bonus", True)
        self.use_custom_metric = config.get("use_custom_metric", False)
        self.use_scalar_shaping = config.get("use_scalar_shaping", True)

        self.custom_fn: Optional[Callable] = config.get("custom_fn", None)
        self.per_symbol_fn: Dict[str, Callable] = config.get("per_symbol_fn", {})

        self.confidence_weight = weights.get("confidence_weight", 0.25)
        self.min_conf_threshold = weights.get("min_confidence_threshold", 0.55)

        self.hold_penalty = weights.get("hold_penalty", -0.002)
        self.hold_bonus = weights.get("hold_bonus", 0.001)
        self.hold_threshold = weights.get("hold_threshold", 0.003)

        self.clip_rewards = weights.get("clip_rewards", True)
        self.reward_clip_value = weights.get("reward_clip_value", 1.0)
        self.reward_scale = weights.get("reward_scale", 0.00001)
        self.reward_buy = reward.get("reward_buy", 1.0)
        # print(f"Reward Buy: {self.reward_buy}")
        self.reward_sell = reward.get("reward_sell", 1.0)
        # print(f"Reward Sell: {self.reward_sell}")
        self.reward_hold = reward.get("reward_hold", 0.5)
        # print(f"Reward Hold: {self.reward_hold}")
        self.penalty_action_flip = reward.get("penalty_action_flip", 0.5)
        # print(f"Penalty Action Flip: {self.penalty_action_flip}")
        # self.reward_scaling = reward.get("reward_scaling", 1.0)
        # print(f"Reward Scaling: {self.reward_scaling}")
        self.reward_profit = reward.get("reward_profit", 1.0)
        # print(f"Reward Profit: {self.reward_profit}")
        self.penalty_loss = reward.get("penalty_loss", 1.0)
        # print(f"Penalty Loss: {self.penalty_loss}")

    def __call__(self, raw_reward: float) -> float:
        shaped = float(raw_reward)

        if self.use_scalar_shaping:
            shaped *= self.alpha
            if self.use_entropy_bonus:
                if self.entropy_type == "squared":
                    shaped += -self.beta * (shaped ** 2)
                else:
                    shaped += -self.beta * abs(shaped)

            if self.use_custom_metric:
                if self.custom_fn:
                    shaped += self.gamma * self.custom_fn(raw_reward)
                elif self.symbol in self.per_symbol_fn:
                    shaped += self.gamma * self.per_symbol_fn[self.symbol](raw_reward)
        if self.introspect:
            self._debug_log(
        latent=torch.tensor([[0]]),  # fake input to match signature
        action_probs=torch.tensor([[0]]),
        next_latent=torch.tensor([[0]]),
        decoded=torch.tensor([[0.0, 0.0]]),  # simulate
        reward=torch.tensor([shaped]),
        confidence=torch.tensor([1.0]),
        action_idx=torch.tensor([1])
    )


        return float(shaped)

    def shape(
        self,
        latent: torch.Tensor,
        action_logits: torch.Tensor,
        next_latent: torch.Tensor,
        decoded: torch.Tensor,
        raw_obs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        is_1d = (latent.dim() == 1)
        if is_1d:
            latent = latent.unsqueeze(0)
            action_logits = action_logits.unsqueeze(0)
            next_latent = next_latent.unsqueeze(0)
            decoded = decoded.unsqueeze(0)
            if raw_obs is not None:
                raw_obs = raw_obs.unsqueeze(0)

        batch_size = latent.shape[0]
        rewards = torch.zeros(batch_size, device=latent.device)

        action_probs = torch.softmax(action_logits, dim=1)
        confidence = torch.max(action_probs, dim=1).values.detach()
        action_idx = torch.argmax(action_probs, dim=1)

        current_price = decoded[:, 0].clamp(min=1e-3)
        next_price = decoded[:, 1]
        pct_change = (next_price - current_price) / current_price
        pct_change = pct_change.clamp(-0.05, 0.05)

        for i in range(batch_size):
            a = action_idx[i].item()
            delta = pct_change[i].item()
            conf = confidence[i].item()

            # 🚀 Action-based reward logic
            if a == 0:  # SELL
                base_reward = (-delta) * self.reward_sell * (1.0 + conf * self.confidence_weight)

            elif a == 2:  # BUY
                base_reward = delta * self.reward_buy * (1.0 + conf * self.confidence_weight)

            elif a == 1:  # HOLD
                if conf < self.min_conf_threshold:
                    base_reward = self.hold_penalty * 0.5  # weaker penalty for unsure HOLD
                elif abs(delta) < self.hold_threshold:
                    base_reward = self.hold_bonus * (1.0 + conf * self.confidence_weight)
                else:
                    base_reward = self.hold_penalty * (1.0 + conf * self.confidence_weight)

            else:
                base_reward = 0.0

            rewards[i] = base_reward
        rewards = rewards * self.reward_scale

        # 🎲 Add entropy shaping
        if self.use_entropy_bonus:
            if self.entropy_type == "abs":
                entropy = -torch.mean(torch.abs(action_logits), dim=1)
            else:
                entropy = -torch.mean(torch.pow(action_logits, 2), dim=1)
            rewards = rewards + self.beta * entropy


        # 🧪 Add custom reward
        if self.use_custom_metric:
            custom_rewards = None
            if self.custom_fn:
                custom_rewards = self.custom_fn(latent, action_logits, next_latent, decoded, raw_obs)
            elif self.symbol in self.per_symbol_fn:
                fn = self.per_symbol_fn[self.symbol]
                custom_rewards = fn(latent, action_logits, next_latent, decoded, raw_obs)
            if isinstance(custom_rewards, torch.Tensor):
                rewards = rewards+self.gamma * custom_rewards

        # 🚀 Amplify reward scale
        rewards = rewards * self.reward_scale

        # ✂️ Final clip
        if self.clip_rewards:
            rewards = torch.clamp(rewards, -self.reward_clip_value, self.reward_clip_value)
        # print("[DEBUG] Decoded price diffs:", (next_price - current_price).abs().mean().item())

        if is_1d:
            rewards = rewards.squeeze(0)

        return rewards

    def _debug_log(self, latent, action_probs, next_latent, decoded, reward, confidence, action_idx):
        action_indices = action_idx.tolist()
        action_names = [ACTION_LABELS.get(a, "UNKNOWN") for a in action_indices]
        action_counts = torch.bincount(action_idx, minlength=3)

        print("\n🧠 [RewardShaper Debug Info]")
        print(f"Latent → mean: {latent.mean():.4f}, std: {latent.std():.4f}")
        print(f"Next Latent → mean: {next_latent.mean():.4f}, norm: {next_latent.norm():.4f}")
        print(f"Action Distribution → SELL: {action_counts[0]}, HOLD: {action_counts[1]}, BUY: {action_counts[2]}")
        print("Action Summary (first 5):")
        for i, a in enumerate(action_names[:5]):
            print(f"  [{i}] → {a} (Confidence: {confidence[i]:.4f})")
        print("Decoded Price Sample (first 5):")
        for i in range(min(5, decoded.shape[0])):
            print(f"  [{i}] P0: {decoded[i, 0]:.4f}, P1: {decoded[i, 1]:.4f}")
        print(f"Shaped Reward → mean: {reward.mean():.6f}, max: {reward.max():.6f}, min: {reward.min():.6f}")
        print("=====================================================\n")
