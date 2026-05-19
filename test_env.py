import os
import sys
import yaml
import torch
import numpy as np

PROJECT_ROOT = os.path.abspath("/home/prateek/Code/personal/Veryonyx")
os.chdir(PROJECT_ROOT)
sys.path.append(os.path.abspath("Neuronova"))

from models.dreamer.dreamer_rl_agent import load_df_dict
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv

config = yaml.safe_load(open("Neuronova/models_trained/dreamer_000003/config.yaml"))
symbol_timeframes = config["data"]["symbol_timeframes"]

real_data = load_df_dict(symbol_timeframes, base_path="Neuronova/data")

imagined_data = {}
for sym, tfs in config["paths"]["imagined_data_per_symbol"].items():
    if sym not in symbol_timeframes:
        continue
    imagined_data[sym] = {}
    for tf, path in tfs.items():
        if tf not in symbol_timeframes[sym]:
            continue
        import pandas as pd
        df = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
        imagined_data[sym][tf] = df.astype(np.float32).values

env = MultiTFMultiSymbolEnv(
    df_dict=real_data,
    imagined_data=imagined_data,
    fusion_mode=True,
    use_encoder=False,
    device="cpu",
    obs_len=32,
    reward_shaping=True,
)

obs, _ = env.reset()
print(f"ENV RESET OBS SHAPE: {obs.shape}")

# Also test step
obs_step, _, _, _, _ = env.step(2)
print(f"ENV STEP OBS SHAPE: {obs_step.shape}")

print(f"has_imagination: {env.has_imagination}")
