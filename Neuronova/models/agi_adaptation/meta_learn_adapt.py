import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy
from tqdm import tqdm
import random
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# Config
ROOT = "."
DATA_DIR = os.path.join(ROOT, "data")
META_MODEL_SAVE_PATH = os.path.join(ROOT, "models", "meta", "meta_maml.pt")
os.makedirs(os.path.dirname(META_MODEL_SAVE_PATH), exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 20
BATCH_SIZE = 32
META_LR = 1e-3
INNER_LR = 1e-2
META_EPOCHS = 10
INNER_STEPS = 1
GRAD_CLIP = 1.0
NUM_WORKERS = 4

# Dataset
class MetaTimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def prepare_symbol_dataset(symbol, interval="15m"):
    path = os.path.join(DATA_DIR, symbol, interval, "labeled_elite.parquet")
    df = pd.read_parquet(path)
    feature_cols = [c for c in df.columns if c not in ["symbol", "timestamp", "target"]]
    X = df[feature_cols].values
    y = df["target"].values
    X_seq = np.stack([X[i:i+SEQ_LEN] for i in range(len(X) - SEQ_LEN)])
    y_seq = y[SEQ_LEN:]
    return X_seq, y_seq

# Model
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * SEQ_LEN, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# MAML Inner Loop with safe param updates
def maml_inner_loop(model, support_loader, query_loader, loss_fn, inner_lr, inner_steps):
    fast_model = deepcopy(model).to(DEVICE)
    fast_model.train()

    for _ in range(inner_steps):
        for xb, yb in support_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = fast_model(xb)
            loss = loss_fn(logits, yb)
            grads = torch.autograd.grad(loss, fast_model.parameters(), create_graph=True)
            with torch.no_grad():
                for p, g in zip(fast_model.parameters(), grads):
                    p -= inner_lr * g

    fast_model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in query_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = fast_model(xb)
            loss = loss_fn(logits, yb)
            total_loss += loss.item() * len(yb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += len(yb)

    avg_loss = total_loss / total
    avg_acc = correct / total
    return torch.tensor(avg_loss, device=DEVICE), avg_acc

# Meta Training
def meta_train(symbols):
    print(f"🚀 Starting MAML meta-training on GPU: {torch.cuda.get_device_name(0)}")

    random.seed(42)
    torch.manual_seed(42)
    symbol_datasets = {}
    for symbol in symbols:
        X, y = prepare_symbol_dataset(symbol)
        split = int(0.5 * len(X))
        symbol_datasets[symbol] = {
            "support": MetaTimeSeriesDataset(X[:split], y[:split]),
            "query": MetaTimeSeriesDataset(X[split:], y[split:])
        }

    input_dim = X.shape[2]
    model = MLP(input_dim).to(DEVICE)
    # model = torch.compile(model)  # Uncomment if using PyTorch 2.x

    optimizer = torch.optim.Adam(model.parameters(), lr=META_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=3, T_mult=2)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(META_EPOCHS):
        model.train()
        total_meta_loss = 0.0
        total_meta_acc = 0.0
        random.shuffle(symbols)

        for symbol in tqdm(symbols, desc=f"Meta Epoch {epoch+1}/{META_EPOCHS}"):
            support_loader = DataLoader(symbol_datasets[symbol]["support"], batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=NUM_WORKERS)
            query_loader = DataLoader(symbol_datasets[symbol]["query"], batch_size=BATCH_SIZE, pin_memory=True, num_workers=NUM_WORKERS)

            loss, acc = maml_inner_loop(model, support_loader, query_loader, loss_fn, INNER_LR, INNER_STEPS)
            total_meta_loss += loss
            total_meta_acc += acc

        avg_meta_loss = total_meta_loss / len(symbols)
        avg_meta_acc = total_meta_acc / len(symbols)

        optimizer.zero_grad()
        avg_meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        print(f"✅ [Meta Epoch {epoch+1}] Loss: {avg_meta_loss.item():.4f} | Accuracy: {avg_meta_acc:.4f}")

        torch.save(model.state_dict(), META_MODEL_SAVE_PATH)

    print(f"✅ Meta-learned model saved to: {META_MODEL_SAVE_PATH}")

# Entry
if __name__ == "__main__":
    target_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    meta_train(target_symbols)
