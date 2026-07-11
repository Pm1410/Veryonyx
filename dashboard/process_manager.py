"""
process_manager.py — subprocess lifecycle for runners and training scripts.
Manages start/stop of bybit_paper_runner.py instances and training scripts,
piping their stdout into circular log buffers accessible to the WebSocket.
"""

import os
import re
import sys
import signal
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from typing import Optional

# ── Config ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VENV_PYTHON = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
PYTHON = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable

RUNNER_SCRIPT = os.path.join(PROJECT_ROOT, "Neuronova", "execution", "bybit_paper_runner.py")
BACKTEST_SCRIPT = os.path.join(PROJECT_ROOT, "Neuronova", "backtest", "backtest_king.py")

SPECIALIST_SCRIPTS = {
    "lgbm":        os.path.join(PROJECT_ROOT, "Neuronova", "models", "classical_ml", "train_lgbm.py"),
    "xgboost":     os.path.join(PROJECT_ROOT, "Neuronova", "models", "classical_ml", "train_xgb.py"),
    "catboost":    os.path.join(PROJECT_ROOT, "Neuronova", "models", "classical_ml", "train_catboost.py"),
    "lstm":        os.path.join(PROJECT_ROOT, "Neuronova", "models", "predictive_models", "train_lstm.py"),
    "transformer": os.path.join(PROJECT_ROOT, "Neuronova", "models", "predictive_models", "train_transformer.py"),
    "tft":         os.path.join(PROJECT_ROOT, "Neuronova", "models", "predictive_models", "train_tft.py"),
    "neuralode":   os.path.join(PROJECT_ROOT, "Neuronova", "models", "predictive_models", "train_neuralode_transformer.py"),
    "darwin":      os.path.join(PROJECT_ROOT, "Neuronova", "models", "evolutionary", "train_darwin.py"),
    "meta_king":   os.path.join(PROJECT_ROOT, "Neuronova", "models", "train_meta_model.py"),
    "all":         os.path.join(PROJECT_ROOT, "Neuronova", "models", "train_all_models.py"),
}

LOG_BUFFER_SIZE = 500

# Regex patterns for training progress detection
PROGRESS_PATTERNS = [
    re.compile(r"[Ff]old\s+(\d+)/(\d+)"),
    re.compile(r"[Ee]poch\s+(\d+)/(\d+)"),
    re.compile(r"\[(\d+)/(\d+)\]"),
    re.compile(r"Step\s+(\d+)/(\d+)"),
    re.compile(r"(\d+)%"),
]


def _parse_progress(line: str) -> Optional[float]:
    """Extract 0.0–1.0 progress fraction from a log line."""
    for pattern in PROGRESS_PATTERNS:
        m = pattern.search(line)
        if m:
            groups = m.groups()
            if len(groups) == 2:
                try:
                    current, total = float(groups[0]), float(groups[1])
                    if total > 0:
                        return min(1.0, current / total)
                except ValueError:
                    pass
            elif len(groups) == 1:
                try:
                    pct = float(groups[0])
                    return min(1.0, pct / 100.0)
                except ValueError:
                    pass
    return None


class ProcessManager:
    """
    Manages subprocess lifecycle for trading runners and training scripts.
    Thread-safe: all mutations protected by self._lock.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.runners: dict[str, subprocess.Popen] = {}   # symbol -> process
        self.trainer: Optional[subprocess.Popen] = None
        self.trainer_script: str = ""
        self.trainer_start_time: Optional[float] = None
        self.trainer_progress: float = 0.0
        self.trainer_macro_progress: dict = {}
        self.trainer_macro_current_symbol: Optional[str] = None

        self.backtester: Optional[subprocess.Popen] = None
        self.backtester_model: str = ""
        self.backtester_symbol: str = ""
        self.backtester_start_time: Optional[float] = None
        self.backtester_progress: float = 0.0

        # Circular log buffers — one per channel
        self.log_buffers: dict[str, deque] = {
            "BTCUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "ETHUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "SOLUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "BNBUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "AVAXUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "DOGEUSDT": deque(maxlen=LOG_BUFFER_SIZE),
            "Training": deque(maxlen=LOG_BUFFER_SIZE),
            "Backtest": deque(maxlen=LOG_BUFFER_SIZE),
        }
        # Log indices for incremental streaming
        self.log_indices: dict[str, int] = {k: 0 for k in self.log_buffers}

    # ── Log reading threads ─────────────────────────────────────────────────────

    def _read_stdout(self, proc: subprocess.Popen, channel: str):
        """Daemon thread: reads stdout from a process into the channel's log buffer."""
        try:
            for raw_line in iter(proc.stdout.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if not line:
                    continue
                ts = datetime.utcnow().strftime("%H:%M:%S")
                entry = f"[{ts}] {line}"
                with self._lock:
                    self.log_buffers[channel].append(entry)
                    self.log_indices[channel] += 1
                    # Update training progress
                    if channel == "Training":
                        prog = _parse_progress(line)
                        if prog is not None:
                            self.trainer_progress = prog
                            
                        # Parse macro-level orchestration
                        m_start = re.search(r"MASTER PIPELINE STARTING FOR (\w+)", line)
                        if m_start:
                            self.trainer_macro_current_symbol = m_start.group(1)
                            if self.trainer_macro_current_symbol not in self.trainer_macro_progress:
                                self.trainer_macro_progress[self.trainer_macro_current_symbol] = {}
                                
                        if getattr(self, "trainer_macro_current_symbol", None):
                            sym = self.trainer_macro_current_symbol
                            m_done = re.search(r"✅\s+(.+?)\s+completed", line)
                            if m_done:
                                self.trainer_macro_progress[sym][m_done.group(1).strip()] = "✅"
                            m_fail = re.search(r"❌\s+(.+?)\s+(FAILED|ERROR)", line)
                            if m_fail:
                                self.trainer_macro_progress[sym][m_fail.group(1).strip()] = "❌"
                            m_skip = re.search(r"⚠️\s+Skipping\s+(.+?)\s+—", line)
                            if m_skip:
                                self.trainer_macro_progress[sym][m_skip.group(1).strip()] = "⏩"
        except Exception:
            pass

    # ── Runner management ───────────────────────────────────────────────────────

    def start_runner(self, symbol: str) -> dict:
        """Spawn bybit_paper_runner.py for symbol. Returns {success, message}."""
        with self._lock:
            if symbol in self.runners:
                proc = self.runners[symbol]
                if proc.poll() is None:
                    return {"success": False, "message": f"{symbol} runner already running (PID {proc.pid})"}
                else:
                    del self.runners[symbol]

        try:
            proc = subprocess.Popen(
                [PYTHON, "-u", RUNNER_SCRIPT, "--symbol", symbol],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=PROJECT_ROOT,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self.runners[symbol] = proc
            # Start log reader daemon thread
            t = threading.Thread(target=self._read_stdout, args=(proc, symbol), daemon=True)
            t.start()
            return {"success": True, "message": f"{symbol} runner started (PID {proc.pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to start {symbol} runner: {e}"}

    def stop_runner(self, symbol: str) -> dict:
        """Send SIGTERM to runner process group, wait 5s, then SIGKILL. Returns {success, message}."""
        with self._lock:
            proc = self.runners.get(symbol)

        if proc is None:
            return {"success": False, "message": f"No running runner found for {symbol}"}

        try:
            pid = proc.pid
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                proc.send_signal(signal.SIGTERM)
            
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(pid)
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait()
            with self._lock:
                self.runners.pop(symbol, None)
            
            # Write STOPPED status to telemetry so dashboard unfreezes
            try:
                import json
                telemetry_path = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "runner_telemetry.json")
                if os.path.exists(telemetry_path):
                    with open(telemetry_path, "r") as f:
                        data = json.load(f)
                    data["status"] = "STOPPED"
                    data["last_update_utc"] = datetime.utcnow().isoformat() + "Z"
                    with open(telemetry_path, "w") as f:
                        json.dump(data, f)
            except Exception as e:
                print(f"Error updating telemetry on stop: {e}")

            return {"success": True, "message": f"{symbol} runner stopped (was PID {pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to stop {symbol} runner: {e}"}

    def get_runner_status(self, symbol: str) -> str:
        """Returns: LIVE / STOPPED / CIRCUIT_BREAK"""
        with self._lock:
            proc = self.runners.get(symbol)
            if proc is not None and proc.poll() is None:
                # Check last 50 log lines for circuit breaker
                logs = list(self.log_buffers.get(symbol, []))[-50:]
                for line in reversed(logs):
                    if "Circuit breaker" in line or "circuit breaker" in line:
                        return "CIRCUIT_BREAK"
                return "LIVE"
            
            # If no local process, check if a remote runner is active via telemetry file
            telemetry_path = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "runner_telemetry.json")
            if os.path.exists(telemetry_path):
                try:
                    import json
                    with open(telemetry_path, "r") as f:
                        data = json.load(f)
                    
                    status = data.get("status")
                    last_update_str = data.get("last_update_utc")
                    
                    if status in ("WAITING", "INFERENCE", "STARTING", "LIVE") and last_update_str:
                        # Check if the telemetry was updated recently (e.g. within 20 minutes)
                        last_update_str = last_update_str.replace("Z", "")
                        last_update = datetime.fromisoformat(last_update_str)
                        delta = datetime.utcnow() - last_update
                        if abs(delta.total_seconds()) < 1200:  # 20 minutes
                            return "LIVE"
                    elif status == "CIRCUIT_BREAK" and last_update_str:
                        last_update_str = last_update_str.replace("Z", "")
                        last_update = datetime.fromisoformat(last_update_str)
                        delta = datetime.utcnow() - last_update
                        if abs(delta.total_seconds()) < 1200:
                            return "CIRCUIT_BREAK"
                except Exception as e:
                    print(f"Error reading telemetry status for {symbol}: {e}")

            return "STOPPED"

    def get_all_runner_statuses(self) -> dict:
        return {
            "BTCUSDT": self.get_runner_status("BTCUSDT"),
            "ETHUSDT": self.get_runner_status("ETHUSDT"),
            "SOLUSDT": self.get_runner_status("SOLUSDT"),
            "BNBUSDT": self.get_runner_status("BNBUSDT"),
            "AVAXUSDT": self.get_runner_status("AVAXUSDT"),
            "DOGEUSDT": self.get_runner_status("DOGEUSDT"),
        }

    # ── Training management ─────────────────────────────────────────────────────

    def start_training(self, script_key: str, extra_args: list = None) -> dict:
        """Spawn a training script by key (see SPECIALIST_SCRIPTS). Returns {success, message}."""
        with self._lock:
            if self.trainer is not None and self.trainer.poll() is None:
                return {"success": False, "message": f"Training already running: {self.trainer_script}"}

        script_path = SPECIALIST_SCRIPTS.get(script_key)
        if script_path is None:
            return {"success": False, "message": f"Unknown script key: {script_key}"}
        if not os.path.exists(script_path):
            return {"success": False, "message": f"Script not found: {script_path}"}

        cmd = [PYTHON, "-u", script_path] + (extra_args or [])
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=PROJECT_ROOT,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self.trainer = proc
                self.trainer_script = os.path.basename(script_path)
                self.trainer_start_time = time.time()
                self.trainer_progress = 0.0
                self.trainer_macro_progress = {}
                self.trainer_macro_current_symbol = None
                # Clear training log buffer
                self.log_buffers["Training"].clear()
                self.log_indices["Training"] = 0

            t = threading.Thread(target=self._read_stdout, args=(proc, "Training"), daemon=True)
            t.start()
            return {"success": True, "message": f"Training started: {self.trainer_script} (PID {proc.pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to start training: {e}"}

    def stop_training(self) -> dict:
        """Stop current training process group."""
        with self._lock:
            proc = self.trainer

        if proc is None:
            return {"success": False, "message": "No training process running"}

        try:
            pid = proc.pid
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                proc.send_signal(signal.SIGTERM)
            
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(pid)
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait()
            with self._lock:
                self.trainer = None
                self.trainer_script = ""
                self.trainer_start_time = None
                self.trainer_progress = 0.0
                # Don't clear macro_progress here so user can see final status
            return {"success": True, "message": f"Training stopped (was PID {pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to stop training: {e}"}

    def get_training_status(self) -> dict:
        """Return current training state dict."""
        with self._lock:
            macro = getattr(self, "trainer_macro_progress", {})
            if self.trainer is None or self.trainer.poll() is not None:
                return {"running": False, "script": "", "progress_pct": 0, "elapsed_s": 0, "macro_progress": macro}
            elapsed = time.time() - (self.trainer_start_time or time.time())
            return {
                "running": True,
                "script": self.trainer_script,
                "progress_pct": round(self.trainer_progress * 100, 1),
                "elapsed_s": round(elapsed, 1),
                "macro_progress": macro
            }

    # ── Backtest management ─────────────────────────────────────────────────────

    def start_backtest(self, model: str, symbol: str, interval: str, tp: float, sl: float, conf_min: float, use_dynamic: bool = False, tp_mult: float = 1.5, sl_mult: float = 2.0) -> dict:
        """Spawn a backtest run in the background. Returns {success, message}."""
        with self._lock:
            if self.backtester is not None and self.backtester.poll() is None:
                return {"success": False, "message": f"Backtest already running: {self.backtester_model} on {self.backtester_symbol}"}

        if model.startswith("darwin"):
            script_path = os.path.join(PROJECT_ROOT, "Neuronova", "backtest", "darwin_backtest.py")
        else:
            script_path = BACKTEST_SCRIPT

        cmd = [
            PYTHON, "-u", script_path,
            "--model", model,
            "--symbols", symbol,
            "--interval", interval,
            "--tp", str(tp),
            "--sl", str(sl),
            "--conf-min", str(conf_min),
        ]
        if use_dynamic:
            cmd += ["--use-dynamic", "--tp-mult", str(tp_mult), "--sl-mult", str(sl_mult)]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=PROJECT_ROOT,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self.backtester = proc
                self.backtester_model = model
                self.backtester_symbol = symbol
                self.backtester_start_time = time.time()
                self.backtester_progress = 0.0
                # Clear backtest log buffer
                self.log_buffers["Backtest"].clear()
                self.log_indices["Backtest"] = 0

            t = threading.Thread(target=self._read_stdout, args=(proc, "Backtest"), daemon=True)
            t.start()
            return {"success": True, "message": f"Backtest started: {model} on {symbol} (PID {proc.pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to start backtest: {e}"}

    def stop_backtest(self) -> dict:
        """Stop current backtest process group."""
        with self._lock:
            proc = self.backtester

        if proc is None:
            return {"success": False, "message": "No backtest process running"}

        try:
            pid = proc.pid
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                proc.send_signal(signal.SIGTERM)
            
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(pid)
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait()
            with self._lock:
                self.backtester = None
                self.backtester_model = ""
                self.backtester_symbol = ""
                self.backtester_start_time = None
                self.backtester_progress = 0.0
            return {"success": True, "message": f"Backtest stopped (was PID {pid})"}
        except Exception as e:
            return {"success": False, "message": f"Failed to stop backtest: {e}"}

    def get_backtest_status(self) -> dict:
        """Return current backtest state dict."""
        with self._lock:
            if self.backtester is None or self.backtester.poll() is not None:
                return {"running": False, "model": "", "symbol": "", "progress_pct": 0, "elapsed_s": 0}
            elapsed = time.time() - (self.backtester_start_time or time.time())
            return {
                "running": True,
                "model": self.backtester_model,
                "symbol": self.backtester_symbol,
                "progress_pct": round(self.backtester_progress * 100, 1),
                "elapsed_s": round(elapsed, 1),
            }

    # ── Log access ──────────────────────────────────────────────────────────────

    def get_log_lines(self, channel: str, since_idx: int = 0) -> dict:
        """Return new log lines since since_idx for channel."""
        with self._lock:
            buf = list(self.log_buffers.get(channel, []))
            current_idx = self.log_indices.get(channel, 0)
        new_lines = buf[max(0, since_idx - (current_idx - len(buf))):]
        return {"lines": new_lines, "current_idx": current_idx}

    def get_recent_logs(self, channel: str, n: int = 100) -> list:
        """Return last N log lines for a channel (for initial page load)."""
        with self._lock:
            return list(self.log_buffers.get(channel, []))[-n:]
