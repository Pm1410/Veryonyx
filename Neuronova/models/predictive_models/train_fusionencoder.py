import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
import numpy as np
import pandas as pd
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Neuronova"))

from utils.logger import logger as _log
from models.evolutionary.evaluate_darwin_agent import load_config
from models.dreamer.dreamer_rl_agent import load_df_dict
from models.reinforcement_learning.simulate_rl_env import MultiTFMultiSymbolEnv

CONFIG_PATH = "Neuronova/config/dreamer_config.yaml"

class FusionEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=22):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(output_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        return self.net(x)
    def reconstruct(self, x):
        latent = self.net(x)
        return self.decoder(latent)

class EnvFusionDataset(Dataset):
    def __init__(self, env: MultiTFMultiSymbolEnv, max_samples=100000):
        self.env = env
        self.max_samples = max_samples
        self.obs_list = []
        self._collect_observations()

    def _collect_observations(self):
        total_collected = 0
        while total_collected < self.max_samples:
            obs, _ = self.env.reset()
            done = False
            while not done and total_collected < self.max_samples:
                # squeeze() transforms shape (1, F) to (F,)
                self.obs_list.append(obs.squeeze())
                action = self.env.action_space.sample()
                obs, _, done, _, _ = self.env.step(action)
                total_collected += 1
        self.obs_list = np.array(self.obs_list, dtype=np.float32)

    def __len__(self):
        return len(self.obs_list)

    def __getitem__(self, idx):
        obs = self.obs_list[idx]
        return torch.tensor(obs, dtype=torch.float32), torch.tensor(obs, dtype=torch.float32)

def load_df_dict_fixed(symbol_timeframes, base_path="Neuronova/data"):
    df_dict = {}
    for symbol, timeframes in symbol_timeframes.items():
        df_dict[symbol] = {}
        for tf in timeframes:
            file_path = os.path.join(base_path, f"{symbol}/{tf}/indicators_mtf.parquet")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"❌ Missing data file: {file_path}")
            df = pd.read_parquet(file_path)
            # Always operate as DataFrame!
            # Convert key price columns safely to float
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)
            # Remove confidence/extra columns if present
            if 'confidence' in df.columns:
                df = df.drop(columns=['confidence'])
            # Extra check: if there are unnamed columns at end (from CSV), drop them
            if df.columns[-1].startswith("Unnamed"):
                df = df.iloc[:, :-1]
            # Final check
            if 'close' not in df.columns:
                raise ValueError(f"❌ 'close' column missing after processing for {symbol}-{tf}")
            df = df.select_dtypes(include=[np.number]).astype(np.float32)
            df_dict[symbol][tf] = df
    return df_dict

def load_imagined_data_fixed(imagined_paths):
    imagined_data = {}
    for sym, tf_map in imagined_paths.items():
        imagined_data[sym] = {}
        if isinstance(tf_map, dict):
            for tf, path in tf_map.items():
                path_str = str(path)
                # Check for parquet and fallback to csv, or vice versa
                if not os.path.exists(path_str):
                    alt_path = path_str.replace(".csv", ".parquet") if path_str.endswith(".csv") else path_str.replace(".parquet", ".csv")
                    if os.path.exists(alt_path):
                        path_str = alt_path
                    else:
                        # try prepending Neuronova/ if running from project root
                        alt_path2 = os.path.join("Neuronova", path_str)
                        if os.path.exists(alt_path2):
                            path_str = alt_path2
                        else:
                            alt_path3 = os.path.join("Neuronova", alt_path)
                            if os.path.exists(alt_path3):
                                path_str = alt_path3
                            else:
                                raise FileNotFoundError(f"Imagined latent file not found: {path_str} (tried alternatives)")
                
                if path_str.endswith(".parquet"):
                    df = pd.read_parquet(path_str)
                else:
                    df = pd.read_csv(path_str)
                # Ensure DataFrame and drop extra/confidence col
                if 'confidence' in df.columns:
                    df = df.drop(columns=['confidence'])
                if df.columns[-1].startswith("Unnamed"):
                    df = df.iloc[:, :-1]
                imagined_data[sym][tf] = df.select_dtypes(include=[np.number]).astype(np.float32)
                _log.info(f"Loaded imagined samples from {sym}_{tf}: shape {df.shape}")
        else:
            raise ValueError(f"Expected dict for symbol {sym} in imagined_data_per_symbol")
    return imagined_data

def train_fusion_encoder_with_env(real_data, imagined_data, symbol_timeframes, device=None, batch_size=512, epochs=10):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log.info(f"Starting FusionEncoder training on device: {device}")
    # Use DataFrames everywhere!
    env = MultiTFMultiSymbolEnv(
        df_dict=real_data,
        imagined_data=imagined_data,
        fusion_mode=True,
        use_encoder=False,
        device=device,
        obs_len=32,
        reward_shaping=False
    )
    input_dim = env.observation_space.shape[0]
    _log.info(f"Env fused observation dimension: {input_dim}")
    dataset = EnvFusionDataset(env, max_samples=100000)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    encoder = FusionEncoder(input_dim=input_dim).to(device)
    optimizer = optim.Adam(encoder.parameters(), lr=1e-6)
    criterion = nn.MSELoss()
    scaler = GradScaler()
    for epoch in range(epochs):
        total_loss = 0.0
        encoder.train()
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            if torch.isnan(batch_x).any() or torch.isnan(batch_y).any():
                _log.warning("NaN detected in inputs or targets, skipping batch")
                continue
            optimizer.zero_grad()
            with autocast(device_type="cuda", dtype=torch.float16):
                reconstructed = encoder.reconstruct(batch_x)
                if torch.isnan(reconstructed).any():
                    _log.warning("NaN detected in model outputs, skipping batch")
                    continue
                loss = criterion(reconstructed, batch_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        _log.info(f"Epoch {epoch+1}/{epochs}: Loss {total_loss / len(dataloader):.6f}")
    encoder.eval()
    models_dir = "Neuronova/models/trained/Assets/Global/Predictive Models/fusion_encoder"
    os.makedirs(models_dir, exist_ok=True)
    encoder_state_dict = {f"net.{k}": v for k, v in encoder.net.state_dict().items()}
    torch.save(encoder_state_dict, f"{models_dir}/fusion_encoder_weights.pth")
    _log.info("FusionEncoder weights saved.")

    return encoder

if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    config = load_config(config_path=CONFIG_PATH)
    symbol_timeframes = config.get("symbol_timeframes", config.get("data", {}).get("symbol_timeframes"))
    if not symbol_timeframes:
        raise KeyError("Missing 'symbol_timeframes' in config.")
    all_timeframes = []
    for tf_list in symbol_timeframes.values():
        all_timeframes.extend(tf_list)
    all_timeframes = list(set(all_timeframes))
    paths = config.get("paths", {})
    df_dict = load_df_dict_fixed(symbol_timeframes=symbol_timeframes)
    imagined_paths = paths.get("imagined_data_per_symbol")
    if imagined_paths is None:
        _log.warning("Imagined data missing in config, skipping loading.")
        imagined_paths = {}
    imagined_data = load_imagined_data_fixed(imagined_paths)
    if not imagined_data:
        raise ValueError("No valid imagined data found.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_fusion_encoder_with_env(
        df_dict,
        imagined_data,
        symbol_timeframes,
        device=device,
        batch_size=512,
        epochs=10,
    )
