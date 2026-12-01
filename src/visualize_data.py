
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load processed dataset
df = pd.read_csv("data/processed/train_FD001_processed.csv")

# Create reports folder
Path("reports").mkdir(exist_ok=True)

# Select engine 1
engine = df[df["unit"] == 1]

# Plot 1: RUL over operating cycles
plt.figure(figsize=(10, 5))
plt.plot(engine["cycle"], engine["RUL_target"])
plt.xlabel("Operating Cycles")
plt.ylabel("Remaining Useful Life")
plt.title("Engine 1 - RUL Degradation")
plt.grid(True)
plt.savefig("reports/engine_rul.png")
plt.show()

# Plot 2: Sensor readings
plt.figure(figsize=(12, 5))

for sensor in ["sensor_2", "sensor_3", "sensor_4"]:
    plt.plot(engine["cycle"], engine[sensor], label=sensor)

plt.xlabel("Operating Cycles")
plt.ylabel("Sensor Readings")
plt.title("Engine 1 - Sensor Analysis")
plt.legend()
plt.grid(True)
plt.savefig("reports/sensor_analysis.png")
plt.show()

print("VISUALIZATION COMPLETED!")
print("Charts saved inside reports folder.")
