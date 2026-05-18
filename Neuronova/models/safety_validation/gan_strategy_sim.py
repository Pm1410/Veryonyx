import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# === Config ===
ROOT = "Neuronova"
DATA_PATH = os.path.join(ROOT, "data", "processed", "full_dataset.csv")
SAVE_PATH = os.path.join(ROOT, "adversarial_framework", "gan_generator.pth")
FEATURE_COLUMNS = None  # Auto detect
TARGET_COLUMN = "target"
BATCH_SIZE = 64
EPOCHS = 50
LATENT_DIM = 32

# === Load Data ===
df = pd.read_csv(DATA_PATH)
features = df.drop(columns=["timestamp", "symbol", TARGET_COLUMN], errors="ignore")
FEATURE_COLUMNS = features.columns.tolist()
scaler = MinMaxScaler()
X = torch.tensor(scaler.fit_transform(features.values), dtype=torch.float32)

# === Generator ===
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, output_dim), nn.Tanh()
        )
    def forward(self, z):
        return self.net(z)

# === Discriminator ===
class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# === Initialize Models ===
G = Generator(LATENT_DIM, X.shape[1])
D = Discriminator(X.shape[1])

opt_G = optim.Adam(G.parameters(), lr=0.001)
opt_D = optim.Adam(D.parameters(), lr=0.001)
loss_fn = nn.BCELoss()

# === Training Loop ===
for epoch in range(EPOCHS):
    perm = torch.randperm(X.size(0))
    X_shuffled = X[perm]

    for i in range(0, X.size(0), BATCH_SIZE):
        real = X_shuffled[i:i+BATCH_SIZE]
        batch_size = real.size(0)

        # Real labels
        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)

        # Train Discriminator
        z = torch.randn(batch_size, LATENT_DIM)
        fake = G(z)

        pred_real = D(real)
        pred_fake = D(fake.detach())

        loss_D = loss_fn(pred_real, real_labels) + loss_fn(pred_fake, fake_labels)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # Train Generator
        pred_fake = D(fake)
        loss_G = loss_fn(pred_fake, real_labels)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f}")

# === Save Generator ===
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
torch.save(G.state_dict(), SAVE_PATH)
print(f"✅ GAN generator model saved to {SAVE_PATH}")
