# === models/ssl_dataset.py ===

import torch
from torch.utils.data import Dataset
import numpy as np

class SequenceDataset(Dataset):
    """
    Converts a long feature matrix into fixed-length sequences
    for SSL training using transformer encoders.
    Each sample is a [sequence_len, feature_dim] tensor.
    """

    def __init__(self, data: np.ndarray, sequence_len: int):
        """
        Args:
            data: NumPy array of shape [N, D]
            sequence_len: Length of input sequence for transformer
        """
        self.data = data
        self.sequence_len = sequence_len

    def __len__(self):
        return len(self.data) - self.sequence_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.sequence_len]
        return torch.tensor(x, dtype=torch.float32)
