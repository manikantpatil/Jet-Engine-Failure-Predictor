
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load prepared data
X = np.load("data/processed/X_train.npy")
y = np.load("data/processed/y_train.npy")

print("Input shape:", X.shape)
print("Target shape:", y.shape)

# Split training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 21)),

    tf.keras.layers.Conv1D(
        filters=64, kernel_size=3, activation="relu"
    ),
    tf.keras.layers.MaxPooling1D(pool_size=2),

    tf.keras.layers.Conv1D(
        filters=32, kernel_size=3, activation="relu"
    ),
    tf.keras.layers.GlobalAveragePooling1D(),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
    ]
)

# Evaluate model
predictions = model.predict(X_val).flatten()

mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))
r2 = r2_score(y_val, predictions)

# Save model
Path("models").mkdir(exist_ok=True)
model.save("models/cnn_rul_model.keras")

# Save evaluation results
print("\n===== CNN MODEL RESULTS =====")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

print("\nCNN MODEL TRAINING COMPLETED!")
print("Model saved: models/cnn_rul_model.keras")
