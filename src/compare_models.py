
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
X = np.load("data/processed/X_train.npy")
y = np.load("data/processed/y_train.npy")

# Use the same validation split as training
_, X_val, _, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load trained models
cnn = tf.keras.models.load_model(
    "models/cnn_rul_model.keras"
)

lstm = tf.keras.models.load_model(
    "models/lstm_rul_model.keras"
)

# Predict
cnn_pred = cnn.predict(X_val, verbose=0).flatten()
lstm_pred = lstm.predict(X_val, verbose=0).flatten()

# Calculate metrics
results = []

for name, predictions in [
    ("CNN", cnn_pred),
    ("LSTM", lstm_pred)
]:
    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 4)
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\n===== CNN VS LSTM COMPARISON =====")
print(results_df.to_string(index=False))

# Select best model based on MAE
best_model = results_df.loc[
    results_df["MAE"].idxmin(), "Model"
]

print("\nBest model based on MAE:", best_model)

# Save comparison
results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# Plot comparison
results_df.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("CNN vs LSTM Performance")
plt.ylabel("Error")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/model_comparison.png")
plt.show()

print("\nCOMPARISON COMPLETED!")
