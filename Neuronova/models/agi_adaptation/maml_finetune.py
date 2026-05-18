import os
import torch
import pandas as pd
import numpy as np
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from collections import defaultdict
from copy import deepcopy

# === Config ===
ROOT = "Neuronova"
DATA_PATH = os.path.join(ROOT, "data", "processed", "meta_train.csv")
SAVE_PATH = os.path.join(ROOT, "models", "meta", "maml_finetuned.pth")
META_LR = 0.001
INNER_LR = 0.01
INNER_STEPS = 1
META_EPOCHS = 20
SHOT = 32
QUERY = 32

# === Simple MLP Classifier ===
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    def forward(self, x):
        return self.net(x)

# === Load Symbol-Labeled Data ===
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["timestamp", "symbol", "target"], errors="ignore")
y = df["target"].astype(int)
symbols = df["symbol"].unique()
input_dim = X.shape[1]
output_dim = len(y.unique())

# Split into tasks per symbol
tasks = defaultdict(list)
for symbol in symbols:
    idx = df[df.symbol == symbol].index
    tasks[symbol] = idx.tolist()

# Convert all to tensor
X_tensor = torch.tensor(X.values, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.long)

# === MAML Training Loop ===
meta_model = MLP(input_dim, output_dim)
meta_optimizer = optim.Adam(meta_model.parameters(), lr=META_LR)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(META_EPOCHS):
    meta_grads = [torch.zeros_like(p) for p in meta_model.parameters()]
    task_losses = []
    for symbol in symbols:
        idxs = np.random.choice(tasks[symbol], SHOT + QUERY, replace=False)
        shot_idx, query_idx = idxs[:SHOT], idxs[SHOT:]
        
        # Clone model for inner loop
        clone = deepcopy(meta_model)
        inner_optimizer = optim.SGD(clone.parameters(), lr=INNER_LR)

        # Inner loop (adaptation)
        for _ in range(INNER_STEPS):
            y_pred = clone(X_tensor[shot_idx])
            loss = loss_fn(y_pred, y_tensor[shot_idx])
            inner_optimizer.zero_grad()
            loss.backward()
            inner_optimizer.step()

        # Outer loop (meta-grad)
        y_q = clone(X_tensor[query_idx])
        loss_q = loss_fn(y_q, y_tensor[query_idx])
        task_losses.append(loss_q.item())

        grads = torch.autograd.grad(loss_q, clone.parameters())
        for i, g in enumerate(grads):
            meta_grads[i] += g.detach()

    # Apply average meta-gradients
    for p, g in zip(meta_model.parameters(), meta_grads):
        p.grad = g / len(symbols)
    meta_optimizer.step()
    meta_optimizer.zero_grad()

    print(f"Epoch {epoch+1}/{META_EPOCHS} - Avg Task Loss: {np.mean(task_losses):.4f}")

# === Save Model ===
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
torch.save(meta_model.state_dict(), SAVE_PATH)
print(f"✅ MAML fine-tuned model saved to {SAVE_PATH}")
