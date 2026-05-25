"""
Circuit Breaker — thread-safe watchdog for paper trading.
Tracks consecutive losses and weekly drawdown. Automatically pauses trading
when hard stop thresholds are hit.

Usage:
    cb = CircuitBreaker()
    cb.record_trade(pnl_pct=-0.02)
    if cb.should_trade():
        # proceed with entry
"""

import threading
from collections import deque
from datetime import datetime, timedelta
from typing import Optional

# How many days between model retraining checks
MODEL_RETRAIN_DAYS = 14


class CircuitBreaker:
    """
    Three hard stops:
    1. 7 consecutive stop-loss hits   → pause 48 hours
    2. Weekly PnL drawdown < -8%      → pause 72 hours
    3. MODEL_RETRAIN_DAYS elapsed     → caller prints retrain warning (not a hard pause)
    """

    def __init__(self):
        self.recent_losses: deque = deque(maxlen=7)   # 1 = loss, 0 = win
        self.weekly_pnl: float = 0.0
        self.paused_until: Optional[datetime] = None
        self.lock = threading.Lock()

    def record_trade(self, pnl_pct: float) -> None:
        """
        Record a closed trade result.
        Call this immediately after every trade close before checking should_trade().
        """
        with self.lock:
            self.weekly_pnl += pnl_pct
            self.recent_losses.append(1 if pnl_pct < 0 else 0)

    def should_trade(self) -> bool:
        """
        Returns True if trading is allowed, False if a circuit breaker is active.
        Sets paused_until automatically when a breaker fires.
        """
        with self.lock:
            now = datetime.utcnow()

            # 0. Check active pause timer
            if self.paused_until is not None and now < self.paused_until:
                remaining = (self.paused_until - now).total_seconds() / 3600
                print(f"🔴 Circuit breaker active. Resumes in {remaining:.1f}h "
                      f"({self.paused_until.strftime('%Y-%m-%d %H:%M')} UTC)")
                return False

            # Reset expired pause timer
            if self.paused_until is not None and now >= self.paused_until:
                print("✅ Circuit breaker pause expired. Trading resumed.")
                self.paused_until = None

            # 1. Seven consecutive losses
            if len(self.recent_losses) == 7 and sum(self.recent_losses) == 7:
                self.paused_until = now + timedelta(hours=48)
                print("🚨 Circuit breaker: 7 consecutive losses → paused 48h "
                      f"(until {self.paused_until.strftime('%Y-%m-%d %H:%M')} UTC)")
                return False

            # 2. Weekly drawdown breaker
            if self.weekly_pnl < -0.08:
                self.paused_until = now + timedelta(hours=72)
                print(f"🚨 Circuit breaker: -8% weekly drawdown "
                      f"({self.weekly_pnl:.2%}) → paused 72h "
                      f"(until {self.paused_until.strftime('%Y-%m-%d %H:%M')} UTC)")
                return False

            return True

    def reset_weekly(self) -> None:
        """
        Reset weekly PnL accumulator. Call every Monday 00:00 UTC.
        """
        with self.lock:
            print(f"📅 Weekly reset. Previous week PnL: {self.weekly_pnl:.2%}")
            self.weekly_pnl = 0.0

    def status(self) -> dict:
        """
        Return current circuit breaker state as a dict for logging or display.
        """
        with self.lock:
            return {
                "paused_until": self.paused_until.isoformat() if self.paused_until else None,
                "weekly_pnl": self.weekly_pnl,
                "recent_loss_streak": int(sum(self.recent_losses)),
                "recent_losses_buffer": list(self.recent_losses),
            }
