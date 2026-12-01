
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = Path("data/raw")

# Column names
columns = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load NASA training dataset
train_data = pd.read_csv(
    DATA_PATH / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Display dataset information
print("\n===== NASA C-MAPSS DATASET =====")

print("\nFirst 5 rows:")
print(train_data.head())

print("\nDataset shape:")
print(train_data.shape)

print("\nDataset information:")
print(train_data.info())

print("\nMissing values:")
print(train_data.isnull().sum().sum())

print("\nNumber of engines:")
print(train_data["unit"].nunique())

print("\nTotal sensor columns:")
print(len([c for c in train_data.columns if c.startswith("sensor_")]))

print("\n===== DATASET LOADED SUCCESSFULLY =====")
