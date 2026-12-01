
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import joblib

# Paths
DATA_PATH = Path("data/processed")
MODEL_PATH = Path("models")

MODEL_PATH.mkdir(exist_ok=True)

# Load processed dataset
df = pd.read_csv(DATA_PATH / "train_FD001_processed.csv")

# Sensor columns
sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

# Normalize sensor values
scaler = MinMaxScaler()

df[sensor_columns] = scaler.fit_transform(df[sensor_columns])

# Save scaler
joblib.dump(scaler, MODEL_PATH / "sensor_scaler.pkl")

# Sequence length
sequence_length = 30

X = []
y = []

# Generate sequences separately for each engine
for unit in df["unit"].unique():

    engine_data = df[df["unit"] == unit]

    sensor_data = engine_data[sensor_columns].values
    rul_data = engine_data["RUL_target"].values

    for i in range(len(engine_data) - sequence_length + 1):

        X.append(sensor_data[i:i + sequence_length])
        y.append(rul_data[i + sequence_length - 1])

# Convert to NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# Save prepared data
np.save(DATA_PATH / "X_train.npy", X)
np.save(DATA_PATH / "y_train.npy", y)

# Display results
print("\n===== SEQUENCE GENERATION COMPLETE =====")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Sequence length:", sequence_length)
print("Number of sensors:", len(sensor_columns))
print("Number of training sequences:", len(X))

print("\nSaved:")
print("data/processed/X_train.npy")
print("data/processed/y_train.npy")
print("models/sensor_scaler.pkl")

print("\nDATA READY FOR CNN + LSTM!")
