import os
import yaml
import pandas as pd
import smtplib
from email.mime.text import MIMEText
from datetime import datetime

# === Load Config ===
CONFIG_PATH = os.path.join("Neuronova", "config", "inference_config.yaml")
with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

# Thresholds from config or defaults
alert_cfg = cfg.get('alerts', {})
MAX_DRAWDOWN_PCT = alert_cfg.get('max_drawdown_pct', 10.0)
MIN_WINRATE = alert_cfg.get('min_winrate', 0.4)
MAX_DAILY_LOSS_PCT = alert_cfg.get('daily_loss_pct', -5.0)
EMAIL_ALERT = alert_cfg.get('email_alert', False)
EMAIL_SETTINGS = alert_cfg.get('email_settings', {})

# Paths
BACKTEST_SUMMARY = os.path.join("Neuronova", "reporting", "backtest_summary.csv")
TRADE_LOG = os.path.join("Neuronova", "logs", "trade_log.csv")
LEADERBOARD = os.path.join("Neuronova", "reporting", "leaderboard.csv")

# === Functions ===
def load_data():
    backtest = pd.read_csv(BACKTEST_SUMMARY) if os.path.exists(BACKTEST_SUMMARY) else pd.DataFrame()
    trades = pd.read_csv(TRADE_LOG, parse_dates=["timestamp"]) if os.path.exists(TRADE_LOG) else pd.DataFrame()
    leaderboard = pd.read_csv(LEADERBOARD) if os.path.exists(LEADERBOARD) else pd.DataFrame()
    return backtest, trades, leaderboard


def compute_daily_loss(trades_df):
    if trades_df.empty:
        return 0.0
    now = datetime.utcnow()
    last24 = trades_df[trades_df['timestamp'] > now - pd.Timedelta(hours=24)]
    return last24['pnl_pct'].sum() * 100


def check_metrics():
    backtest, trades, leaderboard = load_data()
    alerts = []

    # Check max drawdown across backtest
    if not backtest.empty:
        worst_dd = backtest['max_drawdown_pct'].max()
        if worst_dd > MAX_DRAWDOWN_PCT:
            alerts.append(f"🚨 Backtest max drawdown {worst_dd:.2f}% exceeds threshold {MAX_DRAWDOWN_PCT}%")

    # Check live winrate
    if not trades.empty:
        closed = trades[trades['status']=='CLOSED']
        if not closed.empty:
            winrate = (closed['pnl_pct'] > 0).mean()
            if winrate < MIN_WINRATE:
                alerts.append(f"⚠️ Live winrate {winrate:.2%} below threshold {MIN_WINRATE:.2%}")
            daily_loss = compute_daily_loss(closed)
            if daily_loss < MAX_DAILY_LOSS_PCT:
                alerts.append(f"🚨 Daily loss {daily_loss:.2f}% exceeds limit {MAX_DAILY_LOSS_PCT}%")

    # Check leaderboard
    if not leaderboard.empty:
        top = leaderboard.nsmallest(3, 'rank_return')
        alerts.append("🏅 Current Top Strategies:")
        alerts.extend([f"{row['symbol']}|{row['model']} → Return: {row['total_return_pct']:.2f}%" for _, row in top.iterrows()])

    return alerts


def send_email(subject, body):
    if not EMAIL_ALERT:
        return
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = EMAIL_SETTINGS.get('from')
    msg['To'] = EMAIL_SETTINGS.get('to')

    server = smtplib.SMTP(EMAIL_SETTINGS.get('smtp_server'), EMAIL_SETTINGS.get('smtp_port'))
    server.starttls()
    server.login(EMAIL_SETTINGS.get('username'), EMAIL_SETTINGS.get('password'))
    server.send_message(msg)
    server.quit()


def main():
    alerts = check_metrics()
    if alerts:
        report = "\n".join(alerts)
        print(report)
        send_email("Neuronova Metrics Alert", report)
    else:
        print(f"{datetime.utcnow()} - All metrics within thresholds.")

if __name__ == '__main__':
    main()
