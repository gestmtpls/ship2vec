import pandas as pd
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset

PROCESSED_DATA_PATH = Path("data/processed")

class ShipMovementDataset(Dataset):
    def __init__(self, seq_len=128):
        self.seq_len = seq_len

        # Load processed data
        data = pd.read_parquet(PROCESSED_DATA_PATH / "cargo_movements.parquet")

        # Group by ship
        self.groups = data.groupby("MMSI")

        # Convert each ship's movement into sequences
        self.sequences = []
        for _, group in self.groups:
            arr = group[["dLAT", "dLON", "SOG", "sin_COG", "cos_COG"]].to_numpy()
            # Slide window
            for i in range(0, len(arr) - seq_len, seq_len):
                self.sequences.append(arr[i:i+seq_len])

        # Convert to tensor
        self.sequences = torch.tensor(self.sequences, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]
