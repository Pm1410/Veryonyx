# utils/write_heartbeat.py

from datetime import datetime

def write_heartbeat(file_path):
    with open(file_path, "w") as f:
        f.write(datetime.now().isoformat())
