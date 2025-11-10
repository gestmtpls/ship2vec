import pandas as pd
import numpy as np
from pathlib import Path

RAW_DATA_PATH = Path("data/raw")
PROCESSED_DATA_PATH = Path("data/processed")
PROCESSED_DATA_PATH.mkdir(exist_ok=True, parents=True)

# Load ship metadata
ships = pd.read_parquet(RAW_DATA_PATH / "2024_NOAA_AIS_ships_01.parquet")

# Keep only cargo vessels
cargo_ships = ships[(ships["VesselType"] >= 70) & (ships["VesselType"] < 80)]["MMSI"].unique()

# Load logs but only keep rows with MMSI in cargo_ships
logs = pd.read_parquet(RAW_DATA_PATH / "2024_NOAA_AIS_logs_01.parquet")
logs = logs[logs["MMSI"].isin(cargo_ships)]

# Sort by vessel and timestamp
logs = logs.sort_values(["MMSI", "BaseDateTime"])

# Compute movement deltas (movement instead of absolute location)
logs["dLAT"] = logs.groupby("MMSI")["LAT"].diff()
logs["dLON"] = logs.groupby("MMSI")["LON"].diff()

# Convert course to sin/cos (smooth directional signal)
logs["COG_rad"] = np.deg2rad(logs["COG"])
logs["sin_COG"] = np.sin(logs["COG_rad"])
logs["cos_COG"] = np.cos(logs["COG_rad"])

# Drop rows missing movement due to diff()
logs = logs.dropna(subset=["dLAT", "dLON"])

# Keep final feature columns
features = ["MMSI", "dLAT", "dLON", "SOG", "sin_COG", "cos_COG"]

data = logs[features]

# Save processed data
data.to_parquet(PROCESSED_DATA_PATH / "cargo_movements.parquet")

print("Preprocessing complete!")
print("Saved to: data/processed/cargo_movements.parquet")
print("Rows:", len(data))
