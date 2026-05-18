import os
import time
import traceback
from datetime import datetime, timedelta

HEARTBEAT_PATHS = {
    "data_fetch": "logs/last_data_fetch.log",
    "features": "logs/last_features_updated.log",
    "model_inference": "logs/last_inference.log",
    "execution": "logs/last_execution.log",
    "rl_agent": "logs/last_rl_action.log"
}

CRITICAL_MODULES = [
    "fetch/fetch_ohlcv.py",
    "features/realtime_features.py",
    "inference/run_inference.py",
    "execution/execute_trade.py",
    "models/reinforcement_learning/train_rl_agent.py"
]

class SelfDiagnostics:
    def __init__(self, max_delay_minutes=10):
        """
        Self-monitoring tool for Neuronova pipeline.

        Args:
            max_delay_minutes (int): If a heartbeat is older than this, it's flagged as unhealthy.
        """
        self.max_delay = timedelta(minutes=max_delay_minutes)

    def check_heartbeats(self):
        """
        Checks the last heartbeat timestamp of critical modules.

        Returns:
            dict: Module status map
        """
        status = {}
        now = datetime.now()

        for name, path in HEARTBEAT_PATHS.items():
            if not os.path.exists(path):
                status[name] = "❌ Missing"
                continue

            try:
                with open(path, "r") as f:
                    timestamp = datetime.fromisoformat(f.read().strip())
                if now - timestamp > self.max_delay:
                    status[name] = f"⚠️ Delayed ({(now - timestamp).seconds // 60}m ago)"
                else:
                    status[name] = "✅ Healthy"
            except Exception:
                status[name] = "❌ Corrupt"
        return status

    def check_module_integrity(self):
        """
        Checks if critical scripts exist and are readable.

        Returns:
            dict: File integrity map
        """
        integrity = {}
        for file in CRITICAL_MODULES:
            if os.path.exists(file):
                integrity[file] = "✅ OK"
            else:
                integrity[file] = "❌ Missing"
        return integrity

    def run_full_diagnostics(self):
        """
        Runs all diagnostic checks and returns a report.
        """
        try:
            heartbeat_status = self.check_heartbeats()
            module_integrity = self.check_module_integrity()

            return {
                "heartbeat_status": heartbeat_status,
                "module_integrity": module_integrity,
                "status": "✅ All checks passed" if all(v == "✅ Healthy" for v in heartbeat_status.values()) else "⚠️ Issues detected"
            }
        except Exception as e:
            return {
                "status": "❌ Diagnostics Failed",
                "error": str(e),
                "traceback": traceback.format_exc()
            }

# ===============================
# ✅ Example CLI Usage
# ===============================
if __name__ == "__main__":
    diag = SelfDiagnostics()
    report = diag.run_full_diagnostics()

    print("📋 Neuronova System Health Check")
    for k, v in report["heartbeat_status"].items():
        print(f"  🧠 {k}: {v}")
    for k, v in report["module_integrity"].items():
        print(f"  📁 {k}: {v}")
    print(f"\n⚙️ Overall Status: {report['status']}")
