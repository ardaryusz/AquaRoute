"""
train.py -- Slope-Features LSTM model for predicting water current velocity
Uses real NOAA station CB1401 data (2024-2025).

Branch : slope-features-experiment (from time-aware-model)
Goal   : Reduce curve-lag by adding motion (slope) features.

Steps:
  1.  Load CSV
  2.  Clean and rename columns
  3.  Sort by time, drop NaN
  4.  Engineer cyclic time features (hour, day-of-year)
  5.  Compute motion features: delta_velocity, acceleration
  6.  Build 50-step input sequences
  7.  Chronological 80/20 train/test split
  8.  Scale features on training data only
  9.  Train LSTM with callbacks (EarlyStopping, ModelCheckpoint, CSVLogger)
  10. Evaluate: LSTM vs naive baseline on test set
  11. Save model, training_log.csv, metrics.json

Features (7 total, input shape: (50, 7)):
  velocity, delta_velocity, acceleration,
  hour_sin, hour_cos, day_of_year_sin, day_of_year_cos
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

os.makedirs("models", exist_ok=True)

# ── 1. Configuration ──────────────────────────────────────────────────────────
DATA_PATH    = "data/data_2425_nns.csv"
MODEL_PATH   = "models/noaa_lstm.keras"
LOG_CSV      = "models/training_log.csv"
METRICS_JSON = "models/metrics.json"

SEQ_LEN    = 50    # number of past timesteps fed to LSTM
EPOCHS     = 8     # max epochs (EarlyStopping may stop earlier)
BATCH_SIZE = 256   # larger batch = faster per-epoch, fits in RAM easily
VAL_SPLIT  = 0.10  # fraction of training sequences used for validation

# ── 2. Load data ──────────────────────────────────────────────────────────────
print("Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Strip any accidental whitespace from column headers
df.columns = df.columns.str.strip()

# Rename columns to clean internal names
df = df.rename(columns={
    "Time":           "timestamp",
    "Velocity_Major": "velocity",
    "Depth":          "depth",
})

# Convert timestamp string to datetime object, sort chronologically
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Drop rows where the feature or target are missing
df = df.dropna(subset=["velocity"])

# ── 3. Engineer cyclic time features ─────────────────────────────────────────
# Cyclic encoding wraps periodic quantities onto the unit circle so the LSTM
# sees the continuity at midnight (hour 0 == hour 24) and year-end (day 1 == day 365).
#
#   hour          = hour + minute/60   (fractional hour in [0, 24))
#   hour_sin      = sin(2*pi * hour / 24)
#   hour_cos      = cos(2*pi * hour / 24)
#
#   day_of_year   = timestamp.dayofyear  (integer in [1, 366])
#   day_of_year_sin = sin(2*pi * day_of_year / 365.25)
#   day_of_year_cos = cos(2*pi * day_of_year / 365.25)

hour_frac = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
df["hour_sin"] = np.sin(2 * math.pi * hour_frac / 24.0)
df["hour_cos"] = np.cos(2 * math.pi * hour_frac / 24.0)

day_of_year = df["timestamp"].dt.dayofyear
df["day_of_year_sin"] = np.sin(2 * math.pi * day_of_year / 365.25)
df["day_of_year_cos"] = np.cos(2 * math.pi * day_of_year / 365.25)

# ── 3b. Motion (slope) features ───────────────────────────────────────────────
# delta_velocity : first-order finite difference of velocity (cm/s per timestep)
#                  Tells the LSTM whether velocity is rising or falling right now.
# acceleration   : second-order difference (rate-of-change of delta_velocity)
#                  Tells the LSTM whether the trend is speeding up or slowing down.
# Both features are computed on the already-sorted, NaN-dropped series and then
# two extra NaN rows (one for each diff()) are dropped before the split.
df["delta_velocity"] = df["velocity"].diff()          # 1 leading NaN
df["acceleration"]   = df["delta_velocity"].diff()    # 1 more leading NaN (2 total)
df = df.dropna(subset=["delta_velocity", "acceleration"]).reset_index(drop=True)

row_count  = len(df)
date_min   = str(df["timestamp"].min())
date_max   = str(df["timestamp"].max())

print(f"Rows loaded  : {row_count:,}")
print(f"Date range   : {date_min}  to  {date_max}")

# ── 4. Create prediction target ───────────────────────────────────────────────
# Target = velocity at the NEXT time step
df["target"] = df["velocity"].shift(-1)
df = df.dropna(subset=["target"])   # last row has no next value

# ── 5. Chronological 80/20 split (before building sequences) ─────────────────
# Important: split on raw rows BEFORE scaling to avoid data leakage.
# Features now include motion (slope) columns alongside cyclic time encodings
# so the LSTM receives both WHERE the velocity is and HOW FAST it is changing.
FEATURES = [
    "velocity",
    "delta_velocity",    # NEW: first-order velocity difference
    "acceleration",      # NEW: second-order velocity difference
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
]
features_raw = df[FEATURES].values
targets_raw  = df["target"].values

split_idx       = int(len(features_raw) * 0.80)
train_features  = features_raw[:split_idx]
test_features   = features_raw[split_idx:]
train_targets   = targets_raw[:split_idx]
test_targets    = targets_raw[split_idx:]

# ── 6. Scale using training data only ────────────────────────────────────────
# MinMaxScaler is fit only on training rows, then applied to test rows.
# This prevents future information from leaking into the scaler.
scaler_X = MinMaxScaler()
train_features_scaled = scaler_X.fit_transform(train_features)
test_features_scaled  = scaler_X.transform(test_features)

scaler_y = MinMaxScaler()
train_targets_scaled = scaler_y.fit_transform(
    train_targets.reshape(-1, 1)
).ravel()
test_targets_scaled = scaler_y.transform(
    test_targets.reshape(-1, 1)
).ravel()

# ── 7. Build 50-step sliding-window sequences ─────────────────────────────────
def build_sequences(feature_array, target_array, seq_len):
    """
    For each position i, create:
      X[i] = feature_array[i : i + seq_len]   shape: (seq_len, n_features)
      y[i] = target_array[i + seq_len]         scalar
    """
    X, y = [], []
    for i in range(len(feature_array) - seq_len):
        X.append(feature_array[i : i + seq_len])
        y.append(target_array[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X_train, y_train = build_sequences(
    train_features_scaled, train_targets_scaled, SEQ_LEN
)
X_test, y_test = build_sequences(
    test_features_scaled, test_targets_scaled, SEQ_LEN
)

n_train = len(X_train)
n_test  = len(X_test)

print(f"Train sequences: {n_train:,}")
print(f"Test  sequences: {n_test:,}")

# ── 8. Build LSTM model ───────────────────────────────────────────────────────
model = Sequential([
    # LSTM reads 50 past timesteps; input has len(FEATURES) channels
    # (velocity + delta_velocity + acceleration + 4 cyclic time features = 7 total)
    # input shape: (50, 7)
    LSTM(64, input_shape=(SEQ_LEN, len(FEATURES))),
    # Dense(1): output is a single scalar -- the next-step velocity
    Dense(1),
])

# Compile with MSE loss and both MAE and RMSE tracked per epoch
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
    Uses plain ASCII only (no Unicode arrows, emojis, or box characters).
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
    # Stop early if val_loss does not improve for 2 consecutive epochs.
    # Restore the weights from the best epoch automatically.
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1,
    ),

    # Save the model to disk every time val_loss improves.
    ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),

    # Write epoch-level metrics to a CSV file after every epoch.
    CSVLogger(filename=LOG_CSV, append=False),

    # Our custom per-epoch ASCII printer
    EpochLogger(),
]

# ── 11. Train ─────────────────────────────────────────────────────────────────
print("\nStarting training ...")
t_train_start = time.time()

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VAL_SPLIT,
    callbacks=callbacks,
    verbose=0,             # suppress Keras default bar; EpochLogger handles output
)

total_training_sec   = time.time() - t_train_start
epochs_completed     = len(history.history["loss"])

# ── 12. Evaluate LSTM on test set ────────────────────────────────────────────
y_pred_scaled = model.predict(X_test, verbose=0).ravel()

# Inverse-transform back to real velocity units (m/s)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

lstm_mae  = float(mean_absolute_error(y_true, y_pred))
lstm_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

# ── 13. Baseline comparison ───────────────────────────────────────────────────
# Naive baseline: predict the LAST velocity in the input window (persistence model).
# "If the current velocity is X, assume the next one will also be X."
# X_test shape: (n_test, SEQ_LEN, n_features)
# FEATURES index 0 is always velocity; use that column for the persistence baseline.
baseline_scaled = X_test[:, -1, 0]   # scaled velocity of the last step in each window

# Inverse-transform using scaler_X (multi-column); velocity is column 0.
# We reconstruct a full-width row of zeros and set only the velocity column
# so that inverse_transform gives the correct velocity scale-back.
dummy = np.zeros((len(baseline_scaled), len(FEATURES)), dtype=np.float32)
dummy[:, 0] = baseline_scaled
baseline_pred = scaler_X.inverse_transform(dummy)[:, 0]   # back to real velocity units

baseline_mae  = float(mean_absolute_error(y_true, baseline_pred))
baseline_rmse = float(np.sqrt(mean_squared_error(y_true, baseline_pred)))

lstm_beats_baseline = (lstm_mae < baseline_mae)

# ── 14. Preserve velocity-only metrics (if they exist and haven't been saved) ──
# Copy the previous velocity-only metrics.json to a separate file so that the
# time-aware results can be compared against the single-feature baseline later.
VELOCITY_ONLY_METRICS_JSON = "models/velocity_only_metrics.json"
if os.path.exists(METRICS_JSON) and not os.path.exists(VELOCITY_ONLY_METRICS_JSON):
    import shutil
    shutil.copy2(METRICS_JSON, VELOCITY_ONLY_METRICS_JSON)
    print(f"  Preserved velocity-only metrics -> {VELOCITY_ONLY_METRICS_JSON}")

# ── 15. Save metrics.json ─────────────────────────────────────────────────────
metrics = {
    # ── Model identity ────────────────────────────────────────────────────────
    "model_type":            "slope-features-lstm",
    "features":              FEATURES,
    "feature_count":         len(FEATURES),
    "time_features_used":    True,
    "motion_features_used":  True,
    # ── Dataset ───────────────────────────────────────────────────────────────
    "dataset_file":          DATA_PATH,
    "row_count":             row_count,
    "date_range_start":      date_min,
    "date_range_end":        date_max,
    # ── Architecture ─────────────────────────────────────────────────────────
    "sequence_length":       SEQ_LEN,
    "train_sequence_count":  n_train,
    "test_sequence_count":   n_test,
    # ── Training ──────────────────────────────────────────────────────────────
    "epochs_completed":      epochs_completed,
    "total_training_time_s": round(total_training_sec, 2),
    # ── Evaluation ────────────────────────────────────────────────────────────
    "lstm_mae":              round(lstm_mae, 6),
    "lstm_rmse":             round(lstm_rmse, 6),
    "baseline_mae":          round(baseline_mae, 6),
    "baseline_rmse":         round(baseline_rmse, 6),
    "lstm_beats_baseline":   lstm_beats_baseline,
}

with open(METRICS_JSON, "w") as f:
    json.dump(metrics, f, indent=2)

# ── 16. Final summary (plain ASCII only) ────────────────────────────────────
print("")
print("=" * 55)
print("  FINAL SUMMARY")
print("=" * 55)
print(f"  Rows loaded         : {row_count:,}")
print(f"  Train sequences     : {n_train:,}")
print(f"  Test sequences      : {n_test:,}")
print(f"  Epochs completed    : {epochs_completed} / {EPOCHS}")
print(f"  Training time       : {total_training_sec:.1f}s")
print("")
print(f"  LSTM     MAE  : {lstm_mae:.4f}")
print(f"  LSTM     RMSE : {lstm_rmse:.4f}")
print("")
print(f"  Baseline MAE  : {baseline_mae:.4f}")
print(f"  Baseline RMSE : {baseline_rmse:.4f}")
print("")
if lstm_beats_baseline:
    print("  RESULT : LSTM beats the naive baseline.")
else:
    print("  RESULT : LSTM does NOT beat the naive baseline.")
print("=" * 55)
print(f"  Model saved   -> {MODEL_PATH}")
print(f"  Training log  -> {LOG_CSV}")
print(f"  Metrics       -> {METRICS_JSON}")
print("=" * 55)
