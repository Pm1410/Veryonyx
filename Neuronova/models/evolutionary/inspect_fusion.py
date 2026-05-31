import torch
import os

path = "Neuronova/models/trained/Assets/Global/Predictive Models/fusion_encoder/fusion_encoder_weights.pth"
if not os.path.exists(path):
    path = "Neuronova/models/trained/fusion_encoder_weights.pth"

if os.path.exists(path):
    sd = torch.load(path, map_location="cpu")
    print(f"Loaded weights from {path}")
    for k, v in sd.items():
        print(f"  {k}: {v.shape}")
else:
    print(f"File not found at {path}")
