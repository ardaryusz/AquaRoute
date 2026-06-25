"""
livetrain.py -- Direct Multi-Step LSTM model for predicting water current velocity.
Uses real NOAA station CB1401 data (2024-2025).

Designed for Live Demo stable 10-point forecasting.
Does not use delta_velocity or acceleration to ensure stability in live prediction.
"""

import os
import math
import time
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    CSVLogger,
    Callback,
)
from tensorflow.keras.metrics import RootMeanSquaredError

# Create output directories if they do not exist
os.makedirs("models", exist_ok=True)

# ── 1. Configuration ──────────────────────────────────────────────────────────
DATA_PATH       = "data/data_2425_nns.csv"
MODEL_PATH      = "models/live_multistep_lstm.keras"
LOG_CSV         = "models/live_multistep_training_log.csv"
METRICS_JSON    = "models/live_multistep_metrics.json"
PREDICTIONS_CSV = "models/live_multistep_predictions.csv"

SEQ_LEN          = 50    # number of past timesteps fed to LSTM
FORECAST_HORIZON = 10    # predict next 10 velocity values directly
EPOCHS           = 8     # max epochs
BATCH_SIZE       = 256   # batch size
VAL_SPLIT        = 0.10  # fraction of training sequences used for validation

# ── 2. Load data ──────────────────────────────────────────────────────────────
print("Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Strip whitespace from column headers
df.columns = df.columns.str.strip()

# Rename columns to clean internal names
df = df.rename(columns={
    "Time":           "timestamp",
    "Velocity_Major": "velocity",
    "Depth":          "depth",
})

# Convert timestamp string to datetime, sort chronologically
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Drop rows where the velocity is missing
df = df.dropna(subset=["velocity"])

# ── 3. Engineer cyclic time features ─────────────────────────────────────────
hour_frac = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
df["hour_sin"] = np.sin(2 * math.pi * hour_frac / 24.0)
df["hour_cos"] = np.cos(2 * math.pi * hour_frac / 24.0)

day_of_year = df["timestamp"].dt.dayofyear
df["day_of_year_sin"] = np.sin(2 * math.pi * day_of_year / 365.25)
df["day_of_year_cos"] = np.cos(2 * math.pi * day_of_year / 365.25)

row_count  = len(df)
date_min   = str(df["timestamp"].min())
date_max   = str(df["timestamp"].max())

print(f"Rows loaded  : {row_count:,}")
print(f"Date range   : {date_min}  to  {date_max}")

# ── 4. Define FEATURES list ──────────────────────────────────────────────────
# Do NOT include delta_velocity or acceleration for live stability
FEATURES = [
    "velocity",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
]

features_raw = df[FEATURES].values
velocity_raw = df["velocity"].values

# ── 5. Chronological 80/20 train/test split ──────────────────────────────────
split_idx       = int(len(features_raw) * 0.80)
train_features  = features_raw[:split_idx]
test_features   = features_raw[split_idx:]
train_velocity  = velocity_raw[:split_idx]
test_velocity   = velocity_raw[split_idx:]

# ── 6. Scaling ───────────────────────────────────────────────────────────────
# Fit scaler_X only on training features
scaler_X = MinMaxScaler()
train_features_scaled = scaler_X.fit_transform(train_features)
test_features_scaled  = scaler_X.transform(test_features)

# Fit scaler_y only on training velocity
scaler_y = MinMaxScaler()
train_velocity_scaled = scaler_y.fit_transform(train_velocity.reshape(-1, 1)).ravel()
test_velocity_scaled  = scaler_y.transform(test_velocity.reshape(-1, 1)).ravel()

# ── 7. Build sliding-window sequences for direct multi-step forecasting ──────
def build_multistep_sequences(feature_array, velocity_array, seq_len, forecast_horizon):
    """
    For each position i:
      X[i] = feature_array[i : i + seq_len]                     shape: (seq_len, n_features)
      y[i] = velocity_array[i + seq_len : i + seq_len + forecast_horizon] shape: (forecast_horizon,)
    """
    X, y = [], []
    for i in range(len(feature_array) - seq_len - forecast_horizon + 1):
        X.append(feature_array[i : i + seq_len])
        y.append(velocity_array[i + seq_len : i + seq_len + forecast_horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X_train, y_train = build_multistep_sequences(
    train_features_scaled, train_velocity_scaled, SEQ_LEN, FORECAST_HORIZON
)
X_test, y_test = build_multistep_sequences(
    test_features_scaled, test_velocity_scaled, SEQ_LEN, FORECAST_HORIZON
)

n_train = len(X_train)
n_test  = len(X_test)

print(f"Train sequences: {n_train:,}")
print(f"Test  sequences: {n_test:,}")

# ── 8. Build LSTM model ───────────────────────────────────────────────────────
model = Sequential([
    LSTM(64, input_shape=(SEQ_LEN, len(FEATURES))),
    Dense(FORECAST_HORIZON),
])

# Compile with MSE loss, monitoring both MAE and RMSE
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae", RootMeanSquaredError(name="rmse")],
)

model.summary()

# ── 9. Custom epoch-feedback callback ─────────────────────────────────────────
class EpochLogger(Callback):
    """
    Prints a clean one-line summary after every epoch.
    """

    def on_train_begin(self, logs=None):
        self._train_start = time.time()
        self._epoch_times = []
        print("")
        print("Epoch | TrainLoss  | ValLoss    | TrainMAE   | ValMAE     "
              "| TrainRMSE  | ValRMSE    | EpochSec | RemainSec")
        print("-" * 100)

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        elapsed_epoch = time.time() - self._epoch_start
        self._epoch_times.append(elapsed_epoch)

        # Estimate remaining time
        avg_epoch_sec = sum(self._epoch_times) / len(self._epoch_times)
        epochs_done   = epoch + 1
        epochs_left   = self.params["epochs"] - epochs_done
        remain_sec    = avg_epoch_sec * epochs_left

        logs = logs or {}
        print(
            f"  {epochs_done:3d}  | "
            f"{logs.get('loss', 0):.6f}   | "
            f"{logs.get('val_loss', 0):.6f}   | "
            f"{logs.get('mae', 0):.6f}   | "
            f"{logs.get('val_mae', 0):.6f}   | "
            f"{logs.get('rmse', 0):.6f}   | "
            f"{logs.get('val_rmse', 0):.6f}   | "
            f"  {elapsed_epoch:6.1f}  | "
            f"  {remain_sec:6.1f}"
        )

    def on_train_end(self, logs=None):
        total = time.time() - self._train_start
        print("-" * 100)
        print(f"Training complete. Total time: {total:.1f}s")

# ── 10. Callbacks ─────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1,
    ),
    ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    CSVLogger(filename=LOG_CSV, append=False),
    EpochLogger(),
]

# ── 11. Train (Conditional execution guard) ───────────────────────────────────
if __name__ == "__main__":
    print("\nStarting training ...")
    t_train_start = time.time()

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=callbacks,
        verbose=0,
    )

    total_training_sec = time.time() - t_train_start
    epochs_completed   = len(history.history["loss"])

    # ── 12. Evaluate LSTM on test set ─────────────────────────────────────────
    # Predict next 10 velocity values directly (direct multi-step prediction)
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    # Inverse-transform to real velocity units (m/s or cm/s)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(y_pred_scaled.shape)
    
    # Extract unscaled actual test sequences and targets for ground truth and baseline
    X_test_unscaled, y_true = build_multistep_sequences(
        test_features, test_velocity, SEQ_LEN, FORECAST_HORIZON
    )

    overall_mae  = float(mean_absolute_error(y_true, y_pred))
    overall_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    per_step_mae  = []
    per_step_rmse = []
    for step in range(FORECAST_HORIZON):
        step_mae  = float(mean_absolute_error(y_true[:, step], y_pred[:, step]))
        step_rmse = float(np.sqrt(mean_squared_error(y_true[:, step], y_pred[:, step])))
        per_step_mae.append(round(step_mae, 6))
        per_step_rmse.append(round(step_rmse, 6))

    # ── 13. Baseline comparison (Persistence baseline) ───────────────────────
    # Predict all 10 future points as the last known real velocity in the input sequence
    last_known_real_velocity = X_test_unscaled[:, -1, 0]
    baseline_pred = np.tile(last_known_real_velocity.reshape(-1, 1), (1, FORECAST_HORIZON))

    baseline_overall_mae  = float(mean_absolute_error(y_true, baseline_pred))
    baseline_overall_rmse = float(np.sqrt(mean_squared_error(y_true, baseline_pred)))

    lstm_beats_baseline = bool(overall_mae < baseline_overall_mae)

    # ── 14. Save predictions CSV ─────────────────────────────────────────────
    # Get timestamps for test forecast starts
    test_timestamps = df["timestamp"].values[split_idx:]
    forecast_times  = test_timestamps[SEQ_LEN : SEQ_LEN + len(y_pred)]
    
    pred_df = pd.DataFrame()
    pred_df["forecast_start_time"] = forecast_times
    for step in range(FORECAST_HORIZON):
        pred_df[f"actual_step_{step+1}"] = y_true[:, step]
        pred_df[f"pred_step_{step+1}"]   = y_pred[:, step]
    
    pred_df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"Saved test set predictions CSV -> {PREDICTIONS_CSV}")

    # ── 15. Save metrics JSON ─────────────────────────────────────────────────
    metrics = {
        "model_type":            "live-direct-multistep-lstm",
        "features":              FEATURES,
        "feature_count":         len(FEATURES),
        "sequence_length":       SEQ_LEN,
        "forecast_horizon":      FORECAST_HORIZON,
        "overall_mae":           round(overall_mae, 6),
        "overall_rmse":          round(overall_rmse, 6),
        "per_step_mae":          per_step_mae,
        "per_step_rmse":         per_step_rmse,
        "baseline_overall_mae":  round(baseline_overall_mae, 6),
        "baseline_overall_rmse": round(baseline_overall_rmse, 6),
        "lstm_beats_baseline":   lstm_beats_baseline,
    }

    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved evaluation metrics JSON -> {METRICS_JSON}")

    # ── 16. Final summary ─────────────────────────────────────────────────────
    print("")
    print("=" * 55)
    print("  FINAL DIRECT MULTI-STEP SUMMARY")
    print("=" * 55)
    print(f"  Rows loaded         : {row_count:,}")
    print(f"  Train sequences     : {n_train:,}")
    print(f"  Test sequences      : {n_test:,}")
    print(f"  Epochs completed    : {epochs_completed} / {EPOCHS}")
    print(f"  Training time       : {total_training_sec:.1f}s")
    print("")
    print(f"  LSTM     Overall MAE  : {overall_mae:.4f}")
    print(f"  LSTM     Overall RMSE : {overall_rmse:.4f}")
    print("")
    print(f"  Baseline Overall MAE  : {baseline_overall_mae:.4f}")
    print(f"  Baseline Overall RMSE : {baseline_overall_rmse:.4f}")
    print("")
    if lstm_beats_baseline:
        print("  RESULT : LSTM beats the persistence baseline.")
    else:
        print("  RESULT : LSTM does NOT beat the persistence baseline.")
    print("=" * 55)
    print(f"  Model saved   -> {MODEL_PATH}")
    print(f"  Training log  -> {LOG_CSV}")
    print(f"  Predictions   -> {PREDICTIONS_CSV}")
    print(f"  Metrics       -> {METRICS_JSON}")
    print("=" * 55)
