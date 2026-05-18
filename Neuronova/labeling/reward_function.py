import numpy as np
from typing import List

def reward_pnl(entry_price, exit_price, position, fee=0.001):
    if entry_price <= 0 or exit_price <= 0:
        return 0.0
    if position == 1:
        pnl = (exit_price - entry_price) / entry_price
    elif position == -1:
        pnl = (entry_price - exit_price) / entry_price
    else:
        return 0.0
    return pnl - 2 * fee


def reward_tp_sl_style(tp_hit, sl_hit, tp_reward=1.0, sl_penalty=-1.0, hold_reward=0.0):
    if tp_hit and not sl_hit:
        return tp_reward
    elif sl_hit and not tp_hit:
        return sl_penalty
    elif tp_hit and sl_hit:
        return sl_penalty * 0.5
    else:
        return hold_reward


def reward_volatility_regime(entry_price, exit_price, position, price_history, threshold=0.015):
    base = reward_pnl(entry_price, exit_price, position)
    if len(price_history) < 20:
        return base
    log_returns = np.diff(np.log(price_history[-20:]))
    realized_vol = np.std(log_returns)
    weight = 1.5 if realized_vol > threshold else 0.6
    return base * weight


def reward_drawdown_penalized(entry_price, exit_price, position, balance_before, balance_after):
    base = reward_pnl(entry_price, exit_price, position)
    if balance_before <= 0:
        return base
    drawdown = max(0, balance_before - balance_after) / (balance_before + 1e-9)
    return base - 2.0 * drawdown


def reward_uncertainty_adjusted(base_reward, uncertainty, scale=0.5):
    confidence = max(0.0, min(1.0, 1.0 - uncertainty))
    return base_reward * (1.0 + scale * confidence)


def reward_ehp_adjusted(base_reward, ehp, decay_rate=0.01):
    decay = np.exp(-decay_rate * max(0.0, ehp))
    return base_reward * decay


def reward_sharpe_adjusted(pnls: List[float], current_reward: float, epsilon=1e-9):
    if len(pnls) < 10:
        return current_reward
    mean = np.mean(pnls)
    std = np.std(pnls)
    if std < epsilon:
        return current_reward
    sharpe_z = mean / std
    return current_reward * (1.0 + np.tanh(sharpe_z))  # bounded boost


def reward_combined(
    entry_price: float,
    exit_price: float,
    position: int,
    price_history: List[float],
    balance_before: float,
    balance_after: float,
    tp_hit: bool = False,
    sl_hit: bool = False,
    uncertainty: float = 0.05,
    ehp: float = 10,
    past_pnls: List[float] = [],
    clip_range: tuple = (-3.0, 3.0),
    return_components: bool = False
) -> float:
    """
    Composite reward function for RL agents in Neuronova.
    Returns clipped final reward with sub-components for analysis (optional).
    """

    # Base metrics
    pnl_reward = reward_pnl(entry_price, exit_price, position)
    vol_reward = reward_volatility_regime(entry_price, exit_price, position, price_history)
    dd_reward = reward_drawdown_penalized(entry_price, exit_price, position, balance_before, balance_after)
    tp_sl_reward = reward_tp_sl_style(tp_hit, sl_hit)

    # Weighted blend
    raw_reward = (
        0.4 * pnl_reward +
        0.25 * vol_reward +
        0.2 * dd_reward +
        0.15 * tp_sl_reward
    )

    # Adjustments
    reward = reward_uncertainty_adjusted(raw_reward, uncertainty)
    reward = reward_ehp_adjusted(reward, ehp)
    reward = reward_sharpe_adjusted(past_pnls, reward)

    # Final clipping
    clipped = np.clip(reward, *clip_range)

    if return_components:
        return {
            "pnl": pnl_reward,
            "vol": vol_reward,
            "dd": dd_reward,
            "tp_sl": tp_sl_reward,
            "blended": raw_reward,
            "adjusted": reward,
            "final": clipped
        }

    return clipped
