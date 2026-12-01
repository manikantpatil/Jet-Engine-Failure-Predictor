
import pandas as pd
from pathlib import Path

# Dataset path
DATA_PATH = Path("data/raw")
OUTPUT_PATH = Path("data/processed")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Column names
columns = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training data
df = pd.read_csv(
    DATA_PATH / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Find the final operating cycle of each engine
max_cycles = df.groupby("unit")["cycle"].max()

# Calculate Remaining Useful Life
df["RUL"] = df["unit"].map(max_cycles) - df["cycle"]

# Cap RUL at 125 cycles for training
df["RUL_target"] = df["RUL"].clip(upper=125)

# Save processed dataset
output_file = OUTPUT_PATH / "train_FD001_processed.csv"
df.to_csv(output_file, index=False)

# Display results
print("\n===== RUL CALCULATION COMPLETE =====")
print("\nFirst 10 rows:")
print(df[["unit", "cycle", "RUL", "RUL_target"]].head(10))

print("\nTotal records:", len(df))
print("Total engines:", df["unit"].nunique())
print("Minimum RUL:", df["RUL"].min())
print("Maximum RUL:", df["RUL"].max())

print("\nSaved file:", output_file)
print("\nDATA PREPARATION SUCCESSFUL!")
