import datetime

USE_EMOJI = True  # Emojis ON by default (set to False if needed)

def _safe(s):
    if not USE_EMOJI:
        # Only replace if emojis are turned off
        replacements = {
            "ℹ️": "INFO", "⚠️": "WARN", "❌": "ERROR", "✅": "OK",
            "🐛": "DEBUG", "📁": "DIR"
        }
        for k, v in replacements.items():
            s = s.replace(k, v)
        s = s.encode("ascii", errors="ignore").decode()
    return s  # Keep emoji if USE_EMOJI is True

def _log(prefix, msg):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    try:
        print(f"{_safe(prefix)} [{now}] {_safe(str(msg))}")
    except UnicodeEncodeError:
        print(f"[{now}] (LOG ERROR: Unicode issue)")

def info(msg):     _log("ℹ️", msg)
def warning(msg):  _log("⚠️", msg)
def error(msg):    _log("❌", msg)
def success(msg):  _log("✅", msg)
def debug(msg):    _log("🐛", msg)

# Optional namespace
class _Logger:
    info = staticmethod(info)
    warning = staticmethod(warning)
    error = staticmethod(error)
    success = staticmethod(success)
    debug = staticmethod(debug)

logger = _Logger()
