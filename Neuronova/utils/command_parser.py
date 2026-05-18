import re
from datetime import datetime

def parse_trade_command(text):
    """
    Parse voice commands like 'buy BTC' or 'set risk to high'.
    Returns dict or None if not matched.
    """
    timestamp = int(datetime.utcnow().timestamp() * 1000)

    if "buy" in text:
        match = re.search(r"buy (\w+)", text)
        if match:
            return {"type": "trade", "action": "buy", "symbol": match.group(1).upper(), "timestamp": timestamp}

    if "sell" in text:
        match = re.search(r"sell (\w+)", text)
        if match:
            return {"type": "trade", "action": "sell", "symbol": match.group(1).upper(), "timestamp": timestamp}

    if "exit all" in text or "close everything" in text:
        return {"type": "exit"}

    if "set risk to" in text:
        match = re.search(r"set risk to (\w+)", text)
        if match:
            return {"type": "adjust", "param": "risk", "value": match.group(1)}

    return None
