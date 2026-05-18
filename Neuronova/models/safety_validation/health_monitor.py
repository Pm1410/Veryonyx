import os
import yaml
import time
from datetime import datetime, timedelta

# === Config ===
ROOT = "Neuronova"
CONFIG_PATH = os.path.join(ROOT, "config", "inference_config.yaml")
LOG_PATHS = {
    'last_signal': os.path.join(ROOT, "reporting", "last_signal.csv"),
    'trade_log': os.path.join(ROOT, "logs", "trade_log.csv"),
    'anomaly_log': os.path.join(ROOT, "logs", "anomaly_log.csv"),
    'retrain_log': os.path.join(ROOT, "logs", "retrain_log.csv"),
    'backtest_summary': os.path.join(ROOT, "reporting", "backtest_summary.csv")
}

# Load config for thresholds
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

HEALTH_THRESHOLD = cfg.get('health_threshold_minutes', 15)
EMAIL_ALERT = cfg.get('email_alert', False)
EMAIL_SETTINGS = cfg.get('email_settings', {})

# === Utilities ===
def file_age_minutes(path):
    """Return file age in minutes; large if missing."""
    if not os.path.exists(path):
        return float('inf')
    mtime = os.path.getmtime(path)
    return (time.time() - mtime) / 60.0


def send_email(subject, body):
    from smtplib import SMTP
    from email.mime.text import MIMEText
    if not EMAIL_ALERT:
        print("Email alerts are disabled.")
        return
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = EMAIL_SETTINGS.get('from')
    msg['To'] = EMAIL_SETTINGS.get('to')
    with SMTP(EMAIL_SETTINGS.get('smtp_server'), EMAIL_SETTINGS.get('smtp_port')) as server:
        server.starttls()
        server.login(EMAIL_SETTINGS.get('username'), EMAIL_SETTINGS.get('password'))
        server.send_message(msg)

# === Health Checks ===
def check_health():
    alerts = []
    now = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
    alerts.append(f"Health Check @ {now}")
    for name, path in LOG_PATHS.items():
        age = file_age_minutes(path)
        status = 'OK' if age <= HEALTH_THRESHOLD else 'STALE'
        alerts.append(f"{name}: {status} (age = {age:.1f} min)")
    return alerts

# === Main ===
if __name__ == '__main__':
    alerts = check_health()
    report = "\n".join(alerts)
    print(report)
    if any('STALE' in line for line in alerts):
        send_email("Neuronova Health Alert", report)
    else:
        print("All systems healthy.")
