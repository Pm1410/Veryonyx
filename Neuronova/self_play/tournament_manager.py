import os
import yaml
import pandas as pd
from datetime import datetime
from sklearn.metrics import accuracy_score

# === Config ===
CONFIG_PATH = os.path.join("Neuronova", "config", "inference_config.yaml")
with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

TOURNAMENT_DIR = os.path.join("Neuronova", "competition", "tournaments")
RESULTS_PATH = os.path.join(TOURNAMENT_DIR, "tournament_results.csv")
os.makedirs(TOURNAMENT_DIR, exist_ok=True)

# === Define Competitors ===
# List of model identifiers and their prediction CSV paths
COMPETITORS = cfg.get('competition', {}).get('competitors', [
    {'name': 'classification', 'path': 'Neuronova/data/soft_preds/BTCUSDT_15m_soft.csv'},
    {'name': 'tp_sl',         'path': 'Neuronova/data/soft_preds/BTCUSDT_15m_tp_sl_preds.csv'},
    {'name': 'rl_agent',      'path': 'Neuronova/reporting/rl_evaluation_detailed.csv'}
])

# Evaluation metrics per competitor
METRICS = []

# === Load Data and Evaluate ===
def evaluate_competitor(comp):
    name = comp['name']
    path = comp['path']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)

    # Determine metric based on data type
    if 'soft' in name:
        # classification: accuracy on hold-out test labels if available
        if 'target' in df.columns:
            y_true = df['target']
            y_pred = df[['class_0', 'class_1', 'class_2']].idxmax(axis=1).str.replace('class_', '').astype(int)
            acc = accuracy_score(y_true, y_pred)
        else:
            acc = None
        return {'model': name, 'accuracy': acc, 'timestamp': datetime.utcnow()}
    elif 'tp_sl' in name:
        # regression: compare to rule-based fixed targets if ground truth exists
        if 'tp_true' in df.columns and 'sl_true' in df.columns:
            mae_tp = (df['tp'] - df['tp_true']).abs().mean()
            mae_sl = (df['sl'] - df['sl_true']).abs().mean()
        else:
            mae_tp = mae_sl = None
        return {'model': name, 'mae_tp': mae_tp, 'mae_sl': mae_sl, 'timestamp': datetime.utcnow()}
    elif 'rl' in name:
        # RL: average total_reward from detailed results
        avg_reward = df['total_reward'].mean() if 'total_reward' in df.columns else None
        return {'model': name, 'avg_reward': avg_reward, 'timestamp': datetime.utcnow()}
    else:
        return {'model': name, 'timestamp': datetime.utcnow()}

# === Main Tournament ===
if __name__ == '__main__':
    results = []
    for comp in COMPETITORS:
        res = evaluate_competitor(comp)
        if res:
            results.append(res)

    # Build DataFrame
    df_res = pd.DataFrame(results)
    df_res.to_csv(RESULTS_PATH, index=False)
    print(f"🏆 Tournament results saved to {RESULTS_PATH}")
    print(df_res)
