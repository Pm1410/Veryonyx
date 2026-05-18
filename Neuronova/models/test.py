import os, torch, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)
f = torch.load("models/deep/ssl/encoder_BTCUSDT_15m.pt", map_location="cpu", weights_only=True)
print(type(f))
if isinstance(f, dict):
    print(f.keys())
