"""
livedemo.py  --  AquaRoute AI Live Demo
=========================================
Standalone Tkinter + Matplotlib application that demonstrates the trained
LSTM model using either live NOAA data or a historical replay.

Two modes
---------
  Mode 1 - Live NOAA Mode
      Download recent CB1401 current predictions from NOAA, take the last
      50 values as the seed window, then predict 1 / 10 / 20 future points
      recursively using the trained LSTM.

  Mode 2 - Historical Replay Mode
      Pick any position in data/data_2425_nns.csv with a slider, use the
      previous 50 velocity values as the seed, predict forward, and compare
      LSTM predictions against actual historical values (MAE, RMSE).

Rules
-----
  * Model is loaded ONCE at startup - never retrained.
  * Scaler is built from the TRAINING portion of data_2425_nns.csv only
    (first 80 %, same 80/20 split as train.py) so it matches the scaler
    used during training exactly.
  * train.py and results_viewer.py are NOT modified or imported.

Requirements (already installed if train.py runs):
  pip install tensorflow scikit-learn matplotlib pandas requests

Run:
  python livedemo.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import json
import math
import os
import threading
from datetime import datetime, timedelta, timezone
from io import StringIO
from math import sqrt
from pathlib import Path

# ── Third-party ───────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("TkAgg")          # must be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import numpy as np
import pandas as pd
import requests
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf

# =============================================================================
# CONSTANTS  (must match train.py exactly)
# =============================================================================

SEQ_LEN      = 50                               # LSTM look-back window length
DATA_PATH    = Path("data/data_2425_nns.csv")   # 2024-2025 training dataset
MODEL_PATH   = Path("models/noaa_lstm.keras")   # saved LSTM
METRICS_JSON = Path("models/metrics.json")      # saved evaluation metrics
LIVE_CSV     = Path("data/live_noaa_cb1401.csv")# where live NOAA data is written
FORECAST_HISTORY_CSV = Path("data/live_forecast_history.csv")

NOAA_URL     = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NOAA_STATION = "cb1401"
VELOCITY_BIN = 40          # only bin present in training data

INTERVAL_MIN = 6           # 6-minute spacing between NOAA prediction rows
LIVE_BLEND_ALPHA = 0.85

# ── Feature list (must match train.py exactly) ───────────────────────────────
FEATURES = [
    "velocity",
    "delta_velocity",
    "acceleration",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
]

# ── Catppuccin Mocha dark-theme palette ──────────────────────────────────────
BG_DARK  = "#1e1e2e"
BG_MID   = "#181825"
BG_LIGHT = "#313244"
ACCENT   = "#cba6f7"
TEXT_MAIN= "#cdd6f4"
TEXT_DIM = "#a6adc8"
BLUE     = "#89b4fa"
GREEN    = "#a6e3a1"
RED      = "#f38ba8"
YELLOW   = "#f9e2af"
TEAL     = "#94e2d5"
ORANGE   = "#fab387"


# =============================================================================
# STARTUP RESOURCE LOADERS
# Each function is called once before the Tkinter window is created.
# =============================================================================

def build_scalers_from_training_data():
    """
    Recreate the scalers by fitting MinMaxScalers on the training portion
    (first 80 %) of the dataset.

    Returns:
      scaler_X_1step   -- fitted on 7 features (with slope/acceleration)
      scaler_X_10step  -- fitted on 5 features (without slope/acceleration)
      scaler_y_10step  -- fitted on 1 feature (velocity)
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")
    print(f"  Building scalers from {DATA_PATH} ...")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "Time":           "timestamp",
        "Velocity_Major": "velocity",
        "Depth":          "depth",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["velocity"])

    # Engineer cyclic time features
    hour_frac = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * math.pi * hour_frac / 24.0)
    df["hour_cos"] = np.cos(2 * math.pi * hour_frac / 24.0)

    day_of_year = df["timestamp"].dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * math.pi * day_of_year / 365.25)
    df["day_of_year_cos"] = np.cos(2 * math.pi * day_of_year / 365.25)

    # 1. 10-step direct model scalers (no slope features, so no NaN rows dropped from diffs)
    features_10 = ["velocity", "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"]
    features_raw_10 = df[features_10].values
    split_idx_10 = int(len(features_raw_10) * 0.80)
    train_features_10 = features_raw_10[:split_idx_10]

    scaler_X_10step = MinMaxScaler()
    scaler_X_10step.fit(train_features_10)

    scaler_y_10step = MinMaxScaler()
    scaler_y_10step.fit(train_features_10[:, 0].reshape(-1, 1))

    # 2. 1-step recursive slope model scaler (needs slope features, drops NaN rows)
    df["delta_velocity"] = df["velocity"].diff()
    df["acceleration"]   = df["delta_velocity"].diff()
    df_clean = df.dropna(subset=["delta_velocity", "acceleration"]).reset_index(drop=True)

    features_1 = [
        "velocity",
        "delta_velocity",
        "acceleration",
        "hour_sin",
        "hour_cos",
        "day_of_year_sin",
        "day_of_year_cos",
    ]
    features_raw_1 = df_clean[features_1].values
    split_idx_1 = int(len(features_raw_1) * 0.80)
    train_features_1 = features_raw_1[:split_idx_1]

    scaler_X_1step = MinMaxScaler()
    scaler_X_1step.fit(train_features_1)

    print("  Scalers successfully built.")
    return scaler_X_1step, scaler_X_10step, scaler_y_10step


def load_metrics_1step():
    path = Path("models/metrics.json")
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_metrics_10step():
    path = Path("models/live_multistep_metrics.json")
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_historical_dataframe():
    """
    Load the full 2024-2025 dataset for Historical Replay.
    Returns a DataFrame with columns [timestamp, velocity], sorted ascending.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "Time":           "timestamp",
        "Velocity_Major": "velocity",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["velocity"])
    return df[["timestamp", "velocity"]].copy()


# =============================================================================
# PREDICTION ENGINE
# =============================================================================

def predict_recursive(model, scaler_X, seed_velocities_raw, n_steps,
                      seed_timestamps=None):
    """
    Recursive (autoregressive) next-step velocity prediction.

    The trained model accepts 7 features per timestep:
      [velocity, delta_velocity, acceleration,
       hour_sin, hour_cos, day_of_year_sin, day_of_year_cos]

    Because the prediction is autoregressive, future timestamps must be
    estimated.  The seed window's last timestamp is used as an anchor;
    each future step is advanced by INTERVAL_MIN minutes.

    Steps for each future point:
      1. Take the last SEQ_LEN rows from the rolling feature window.
      2. Reshape to (1, SEQ_LEN, 7) and feed into the LSTM.
      3. Inverse-transform the scaled prediction -> real cm/s.
      4. Compute the timestamp for the next step (anchor + step * INTERVAL_MIN).
      5. Compute time features for the new timestamp.
      6. Recompute delta_velocity and acceleration from the last two velocities.
      7. Append [vel, dv, acc, h_sin, h_cos, d_sin, d_cos] (scaled) to window.

    Args:
      model               -- loaded Keras LSTM (input shape: (None, 50, 7))
      scaler_X            -- MinMaxScaler fitted on 7-column training features
      seed_velocities_raw -- numpy array, shape (SEQ_LEN,), real cm/s
      n_steps             -- int, number of future points to predict
      seed_timestamps     -- optional pandas DatetimeIndex / array (SEQ_LEN,)
                             for the seed window; if None, a synthetic sequence
                             anchored at 2025-01-01 00:00 UTC is used.

    Returns:
      numpy array, shape (n_steps,), predicted velocity in real cm/s
    """
    import pandas as _pd

    n_features = len(FEATURES)   # 7

    # ── Build the seed feature matrix (SEQ_LEN x 7) ─────────────────────────
    if seed_timestamps is None:
        anchor = _pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
        seed_timestamps = [
            anchor + timedelta(minutes=INTERVAL_MIN * i)
            for i in range(SEQ_LEN)
        ]
    seed_timestamps = _pd.to_datetime(seed_timestamps)

    # Compute cyclic + motion features for each seed row.
    # delta_velocity[i] = velocity[i] - velocity[i-1]  (0.0 for the first row)
    # acceleration[i]   = delta_velocity[i] - delta_velocity[i-1]  (0.0 first)
    seed_rows = []
    prev_vel = None
    prev_dv  = 0.0
    for vel, ts in zip(seed_velocities_raw, seed_timestamps):
        dv  = float(vel) - float(prev_vel) if prev_vel is not None else 0.0
        acc = dv - prev_dv
        h   = ts.hour + ts.minute / 60.0
        doy = ts.dayofyear
        seed_rows.append([
            vel,
            dv,
            acc,
            math.sin(2 * math.pi * h / 24.0),
            math.cos(2 * math.pi * h / 24.0),
            math.sin(2 * math.pi * doy / 365.25),
            math.cos(2 * math.pi * doy / 365.25),
        ])
        prev_vel = vel
        prev_dv  = dv
    seed_matrix_raw = np.array(seed_rows, dtype=np.float32)  # (SEQ_LEN, 7)

    # Scale all 7 seed columns with the 7-column scaler_X
    seed_matrix_scaled = scaler_X.transform(seed_matrix_raw)  # (SEQ_LEN, 7)

    # Use a list-of-rows for easy appending during the autoregressive loop
    window = seed_matrix_scaled.tolist()   # list of SEQ_LEN lists each len 7

    # Track last two real (unscaled) velocities for motion-feature recomputation
    last_vel = float(seed_velocities_raw[-1])
    if len(seed_velocities_raw) >= 2:
        last_dv = float(seed_velocities_raw[-1]) - float(seed_velocities_raw[-2])
    else:
        last_dv = 0.0

    # Anchor timestamp for computing future time features
    last_ts = seed_timestamps[-1]

    predictions_scaled = []

    for step in range(n_steps):
        # Build model input: shape (1, SEQ_LEN, 7)
        x = np.array(
            window[-SEQ_LEN:], dtype=np.float32
        ).reshape(1, SEQ_LEN, n_features)

        # Single-step prediction (scaled velocity; model output is (1,1))
        pred_scaled = float(model.predict(x, verbose=0)[0, 0])
        predictions_scaled.append(pred_scaled)

        # Inverse-transform this step's velocity to real cm/s
        dummy_inv = np.zeros((1, n_features), dtype=np.float32)
        dummy_inv[0, 0] = pred_scaled
        pred_real = float(scaler_X.inverse_transform(dummy_inv)[0, 0])

        # Recompute motion features from predicted velocity
        current_dv  = pred_real - last_vel
        current_acc = current_dv - last_dv
        last_vel    = pred_real
        last_dv     = current_dv

        # Compute next timestamp and cyclic time features
        next_ts  = last_ts + timedelta(minutes=INTERVAL_MIN * (step + 1))
        h_next   = next_ts.hour + next_ts.minute / 60.0
        doy_next = next_ts.dayofyear
        h_sin    = math.sin(2 * math.pi * h_next / 24.0)
        h_cos    = math.cos(2 * math.pi * h_next / 24.0)
        d_sin    = math.sin(2 * math.pi * doy_next / 365.25)
        d_cos    = math.cos(2 * math.pi * doy_next / 365.25)

        # Build new raw row, scale it, then override velocity col with pred_scaled
        new_row_raw = np.array(
            [[pred_real, current_dv, current_acc, h_sin, h_cos, d_sin, d_cos]],
            dtype=np.float32
        )
        new_row_scaled = scaler_X.transform(new_row_raw)   # (1, 7)
        new_row_scaled[0, 0] = pred_scaled                 # ensure velocity exact
        window.append(new_row_scaled[0].tolist())

    # Inverse-transform all predicted (scaled) velocity values back to cm/s.
    dummy = np.zeros((len(predictions_scaled), n_features), dtype=np.float32)
    dummy[:, 0] = predictions_scaled
    preds_real = scaler_X.inverse_transform(dummy)[:, 0]

    return preds_real


def predict_multistep(model_10step, scaler_X_10step, scaler_y_10step, seed_velocities_raw, seed_timestamps):
    """
    Direct multi-step forecast of the next 10 velocity points.
    Accepts 5 features: [velocity, hour_sin, hour_cos, day_of_year_sin, day_of_year_cos]
    """
    # 1. Build the seed feature matrix (SEQ_LEN x 5)
    seed_rows = []
    for vel, ts in zip(seed_velocities_raw, pd.to_datetime(seed_timestamps)):
        h = ts.hour + ts.minute / 60.0
        doy = ts.dayofyear
        seed_rows.append([
            vel,
            math.sin(2 * math.pi * h / 24.0),
            math.cos(2 * math.pi * h / 24.0),
            math.sin(2 * math.pi * doy / 365.25),
            math.cos(2 * math.pi * doy / 365.25),
        ])
    seed_matrix_raw = np.array(seed_rows, dtype=np.float32)  # (SEQ_LEN, 5)

    # Scale all 5 columns with scaler_X_10step
    seed_matrix_scaled = scaler_X_10step.transform(seed_matrix_raw)  # (SEQ_LEN, 5)

    # Build model input: shape (1, SEQ_LEN, 5)
    x = seed_matrix_scaled.reshape(1, SEQ_LEN, 5)

    # Direct prediction (model output is shape (1, 10))
    pred_scaled = model_10step.predict(x, verbose=0)  # (1, 10)

    # Inverse-transform to real velocity units using scaler_y_10step
    pred_real = scaler_y_10step.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()

    return pred_real


# =============================================================================
# NOAA LIVE DATA FETCH
# =============================================================================

def fetch_live_noaa(n_days_back=4):
    """
    Download the most recent CB1401 current predictions from the NOAA API.

    Requests data from (today - n_days_back) to today (UTC).
    With 6-minute spacing, 4 days = ~960 rows, well above the 50-row minimum.

    Args:
      n_days_back -- int, how many past days to request

    Returns:
      (df, status_message)
        df             -- DataFrame [timestamp, velocity], sorted ascending
        status_message -- human-readable string
    """
    today  = datetime.now(timezone.utc)
    past   = today - timedelta(days=n_days_back)

    params = {
        "begin_date": past.strftime("%Y%m%d"),
        "end_date":   today.strftime("%Y%m%d"),
        "station":    NOAA_STATION,
        "product":    "currents_predictions",
        "units":      "metric",
        "time_zone":  "gmt",
        "format":     "csv",
    }

    response = requests.get(NOAA_URL, params=params, timeout=30)

    if response.status_code != 200:
        raise RuntimeError(f"NOAA returned HTTP {response.status_code}.")

    text = response.text

    # NOAA embeds error text inside the CSV body on failure
    if "error" in text.lower() or "Time" not in text:
        raise RuntimeError(
            f"NOAA API returned an error response:\n{text[:300]}"
        )

    # Parse the CSV response
    df = pd.read_csv(StringIO(text))
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "Time":           "timestamp",
        "Velocity_Major": "velocity",
        "Depth":          "depth",
    })

    # Keep only the target bin (matches training data)
    if "Bin" in df.columns:
        df = df[df["Bin"] == VELOCITY_BIN].copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["velocity"])

    if len(df) < SEQ_LEN:
        raise RuntimeError(
            f"NOAA returned only {len(df)} rows, need >= {SEQ_LEN}. "
            "Try increasing n_days_back."
        )

    # Persist to disk so it can be inspected later
    LIVE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LIVE_CSV, index=False)

    latest_ts  = str(df["timestamp"].iloc[-1])
    status_msg = (
        f"Synced {len(df):,} rows | "
        f"Latest: {latest_ts} UTC | "
        f"Saved to {LIVE_CSV}"
    )
    return df, status_msg


# =============================================================================
# MAIN APPLICATION CLASS
# =============================================================================

class LiveDemoApp:
    """
    Tkinter root-window controller.

    Attributes set at __init__ time are the shared resources:
      self.model_1step      -- loaded one-step Keras LSTM
      self.model_10step     -- loaded 10-step Keras LSTM
      self.scaler_X_1step   -- 7-feature MinMaxScaler for 1-step
      self.scaler_X_10step  -- 5-feature MinMaxScaler for 10-step
      self.scaler_y_10step  -- 1-feature MinMaxScaler for 10-step velocity
      self.metrics_1step    -- dict from metrics.json
      self.metrics_10step   -- dict from live_multistep_metrics.json
      self.hist_df          -- full historical DataFrame for Replay mode
      self.live_df          -- cached live NOAA DataFrame (None until first sync)
    """

    def __init__(self, root, model_1step, model_10step, scaler_X_1step, scaler_X_10step, scaler_y_10step, metrics_1step, metrics_10step, hist_df):
        self.root            = root
        self.model_1step     = model_1step
        self.model_10step    = model_10step
        self.scaler_X_1step  = scaler_X_1step
        self.scaler_X_10step = scaler_X_10step
        self.scaler_y_10step = scaler_y_10step
        self.metrics_1step   = metrics_1step
        self.metrics_10step  = metrics_10step
        self.hist_df         = hist_df
        self.live_df         = None          # filled after first NOAA sync
        self._auto_job       = None         # handle for root.after() auto-refresh
        self.active_forecast = None

        # Configure main window
        self.root.title("AquaRoute AI - Live Demo")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(1050, 720)

        # Build UI sections top-to-bottom
        self._build_top_info_panel()
        self._build_mode_bar()
        self._build_controls_area()
        self._build_status_bar()
        self._build_canvas_area()

        # Show placeholder, activate mode, and update model info UI
        self._switch_mode()
        self._update_model_info_ui()

        # Load the last forecast from CSV history if it exists
        self._update_and_load_forecast()

    # =========================================================================
    # UI BUILDERS
    # =========================================================================

    def _build_top_info_panel(self):
        """
        Always-visible banner: model description on the left,
        evaluation metrics on the right.
        """
        panel = tk.Frame(self.root, bg=BG_MID, pady=8, padx=14)
        panel.pack(side=tk.TOP, fill=tk.X)

        # ── Left: title + model info ──────────────────────────────────────────
        left = tk.Frame(panel, bg=BG_MID)
        left.pack(side=tk.LEFT, padx=(0, 30))

        tk.Label(
            left, text="AquaRoute AI  -  Live Demo",
            bg=BG_MID, fg=ACCENT, font=("Segoe UI", 14, "bold")
        ).pack(anchor=tk.W)

        # Model label row
        self.model_lbl_row = tk.Frame(left, bg=BG_MID)
        self.model_lbl_row.pack(anchor=tk.W)
        tk.Label(self.model_lbl_row, text="Model: ", bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.model_val_lbl = tk.Label(self.model_lbl_row, text="", bg=BG_MID, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold"))
        self.model_val_lbl.pack(side=tk.LEFT)

        # Training data label row
        self.data_lbl_row = tk.Frame(left, bg=BG_MID)
        self.data_lbl_row.pack(anchor=tk.W)
        tk.Label(self.data_lbl_row, text="Training Data: ", bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.data_val_lbl = tk.Label(self.data_lbl_row, text="2024-2025  NOAA CB1401  (175,440 rows)", bg=BG_MID, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold"))
        self.data_val_lbl.pack(side=tk.LEFT)

        # Input label row
        self.input_lbl_row = tk.Frame(left, bg=BG_MID)
        self.input_lbl_row.pack(anchor=tk.W)
        tk.Label(self.input_lbl_row, text="Input: ", bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.input_val_lbl = tk.Label(self.input_lbl_row, text="", bg=BG_MID, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold"))
        self.input_val_lbl.pack(side=tk.LEFT)

        # Output label row
        self.output_lbl_row = tk.Frame(left, bg=BG_MID)
        self.output_lbl_row.pack(anchor=tk.W)
        tk.Label(self.output_lbl_row, text="Output: ", bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.output_val_lbl = tk.Label(self.output_lbl_row, text="", bg=BG_MID, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold"))
        self.output_val_lbl.pack(side=tk.LEFT)

        # ── Right: metrics summary ────────────────────────────────────────────
        right = tk.Frame(panel, bg=BG_MID)
        right.pack(side=tk.RIGHT)

        tk.Label(
            right, text="Evaluation Metrics  (2024-2025 held-out test set)",
            bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9, "italic")
        ).pack(anchor=tk.E)

        # Create rows for metrics
        self.metric_labels = {}
        for lbl_name, color in [("LSTM MAE", GREEN), ("LSTM RMSE", GREEN), ("Baseline MAE", ORANGE), ("Baseline RMSE", ORANGE)]:
            row = tk.Frame(right, bg=BG_MID)
            row.pack(anchor=tk.E)
            tk.Label(row, text=f"{lbl_name}: ", bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9)).pack(side=tk.LEFT)
            val_lbl = tk.Label(row, text="", bg=BG_MID, fg=color, font=("Segoe UI", 9, "bold"))
            val_lbl.pack(side=tk.LEFT)
            self.metric_labels[lbl_name] = val_lbl

        self.beats_lbl = tk.Label(right, text="", bg=BG_MID, font=("Segoe UI", 9, "bold"))
        self.beats_lbl.pack(anchor=tk.E, pady=(2, 0))

    def _update_model_info_ui(self):
        """Update top-panel model info and metrics based on the selected horizon."""
        mode = self.mode_var.get()
        if mode == "Live NOAA Mode":
            horizon_str = self.live_horizon_var.get()
            is_1step = (horizon_str == "Next 1 Point")
        else:
            horizon_str = self.replay_horizon_var.get()
            is_1step = (horizon_str == "1")

        if is_1step:
            self.model_val_lbl.config(text="One-step slope model  (models/noaa_lstm.keras)")
            self.input_val_lbl.config(text="Previous 50 velocity values + slope/time features (7 features)")
            self.output_val_lbl.config(text="Next-step velocity forecast (cm/s)")

            m = self.metrics_1step
            def _fmt(key):
                v = m.get(key)
                return f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"

            self.metric_labels["LSTM MAE"].config(text=_fmt("lstm_mae"))
            self.metric_labels["LSTM RMSE"].config(text=_fmt("lstm_rmse"))
            self.metric_labels["Baseline MAE"].config(text=_fmt("baseline_mae"))
            self.metric_labels["Baseline RMSE"].config(text=_fmt("baseline_rmse"))

            beats = m.get("lstm_beats_baseline", False)
            self.beats_lbl.config(
                text="LSTM beats baseline: YES" if beats else "LSTM beats baseline: NO",
                fg=GREEN if beats else RED
            )
        else:
            self.model_val_lbl.config(text="Live direct 10-step model  (models/live_multistep_lstm.keras)")
            self.input_val_lbl.config(text="Previous 50 velocity values + time features (5 features)")
            self.output_val_lbl.config(text="Direct 10-step velocity forecast (cm/s)")

            m = self.metrics_10step
            def _fmt(key):
                v = m.get(key)
                return f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"

            self.metric_labels["LSTM MAE"].config(text=_fmt("overall_mae"))
            self.metric_labels["LSTM RMSE"].config(text=_fmt("overall_rmse"))
            self.metric_labels["Baseline MAE"].config(text=_fmt("baseline_overall_mae"))
            self.metric_labels["Baseline RMSE"].config(text=_fmt("baseline_overall_rmse"))

            beats = m.get("lstm_beats_baseline", False)
            self.beats_lbl.config(
                text="LSTM beats baseline: YES" if beats else "LSTM beats baseline: NO",
                fg=GREEN if beats else RED
            )

    # ─────────────────────────────────────────────────────────────────────────

    def _build_mode_bar(self):
        """Mode dropdown (Live NOAA / Historical Replay)."""
        bar = tk.Frame(self.root, bg=BG_LIGHT, pady=6, padx=14)
        bar.pack(side=tk.TOP, fill=tk.X)

        tk.Label(bar, text="Mode:", bg=BG_LIGHT, fg=TEXT_DIM,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))

        self.mode_var = tk.StringVar(value="Live NOAA Mode")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                        fieldbackground=BG_LIGHT, background=BG_LIGHT,
                        foreground=TEXT_MAIN, selectbackground=BG_DARK,
                        selectforeground=TEXT_MAIN, arrowcolor=ACCENT)

        mode_combo = ttk.Combobox(
            bar,
            textvariable=self.mode_var,
            values=["Live NOAA Mode", "Historical Replay Mode"],
            state="readonly", width=26, font=("Segoe UI", 10),
        )
        mode_combo.pack(side=tk.LEFT)
        mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._switch_mode())

    # ─────────────────────────────────────────────────────────────────────────

    def _build_controls_area(self):
        """
        A shared outer frame that shows EITHER the Live NOAA control strip
        OR the Historical Replay control strip - never both at once.
        """
        self.controls_outer = tk.Frame(self.root, bg=BG_MID, pady=7, padx=14)
        self.controls_outer.pack(side=tk.TOP, fill=tk.X)

        # ── Live NOAA control strip ───────────────────────────────────────────
        self.live_frame = tk.Frame(self.controls_outer, bg=BG_MID)

        self.sync_btn = tk.Button(
            self.live_frame,
            text="Synchronize NOAA Data",
            command=self._sync_noaa,
            bg=BLUE, fg=BG_DARK,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
            activebackground=TEAL,
        )
        self.sync_btn.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(self.live_frame, text="Horizon:", bg=BG_MID, fg=TEXT_DIM,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 4))

        self.live_horizon_var = tk.StringVar(value="Next 10 Points")
        self.live_horizon_combo = ttk.Combobox(
            self.live_frame,
            textvariable=self.live_horizon_var,
            values=["Next 1 Point", "Next 10 Points"],
            state="readonly", width=16, font=("Segoe UI", 10),
        )
        self.live_horizon_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.live_horizon_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_model_info_ui())

        self.predict_btn = tk.Button(
            self.live_frame,
            text="Predict Future",
            command=self._run_live_prediction,
            bg=GREEN, fg=BG_DARK,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
            activebackground="#89dceb",
        )
        self.predict_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.clear_forecast_btn = tk.Button(
            self.live_frame,
            text="Clear Current Forecast",
            command=self._clear_current_forecast,
            bg=RED, fg=BG_DARK,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
            activebackground="#f38ba8",
        )
        self.clear_forecast_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.auto_refresh_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.live_frame,
            text="Auto Refresh Every 60s",
            variable=self.auto_refresh_var,
            command=self._toggle_auto_refresh,
            bg=BG_MID, fg=TEXT_DIM, selectcolor=BG_LIGHT,
            activebackground=BG_MID, activeforeground=TEXT_MAIN,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        # ── Historical Replay control strip ───────────────────────────────────
        self.replay_frame = tk.Frame(self.controls_outer, bg=BG_MID)

        tk.Label(self.replay_frame, text="Start Index:",
                 bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 10)
                 ).pack(side=tk.LEFT, padx=(0, 4))

        # Slider range: enough past data before, enough future data after
        max_slider = max(SEQ_LEN + 1, len(self.hist_df) - 21)
        self.replay_idx_var = tk.IntVar(value=min(SEQ_LEN + 5000, max_slider))
        tk.Scale(
            self.replay_frame,
            from_=SEQ_LEN, to=max_slider,
            orient=tk.HORIZONTAL, length=320,
            variable=self.replay_idx_var,
            bg=BG_MID, fg=TEXT_MAIN, troughcolor=BG_LIGHT,
            highlightthickness=0, sliderlength=16,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(self.replay_frame, text="Horizon:",
                 bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 10)
                 ).pack(side=tk.LEFT, padx=(0, 4))

        self.replay_horizon_var = tk.StringVar(value="10")
        self.replay_horizon_combo = ttk.Combobox(
            self.replay_frame,
            textvariable=self.replay_horizon_var,
            values=["1", "10"],
            state="readonly", width=6, font=("Segoe UI", 10),
        )
        self.replay_horizon_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.replay_horizon_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_model_info_ui())

        self.replay_btn = tk.Button(
            self.replay_frame,
            text="Run Replay",
            command=self._run_replay,
            bg=ORANGE, fg=BG_DARK,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
            activebackground=YELLOW,
        )
        self.replay_btn.pack(side=tk.LEFT)

    # ─────────────────────────────────────────────────────────────────────────

    def _build_status_bar(self):
        """Single-line status message below the controls."""
        sf = tk.Frame(self.root, bg=BG_MID, pady=3, padx=14)
        sf.pack(side=tk.TOP, fill=tk.X)
        self.status_var = tk.StringVar(
            value="Ready. Select a mode and use the controls above."
        )
        tk.Label(
            sf, textvariable=self.status_var,
            bg=BG_MID, fg=TEXT_DIM,
            font=("Segoe UI", 9, "italic"), anchor=tk.W,
        ).pack(fill=tk.X)

    # ─────────────────────────────────────────────────────────────────────────

    def _build_canvas_area(self):
        """
        Matplotlib figure embedded via FigureCanvasTkAgg.
        Below the figure: standard navigation toolbar + Export PNG button.
        """
        canvas_frame = tk.Frame(self.root, bg=BG_DARK)
        canvas_frame.pack(
            side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8)
        )

        # Create figure and axes
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        self.fig.patch.set_facecolor(BG_DARK)
        self.ax.set_facecolor(BG_DARK)

        # Embed in Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
        self.canvas.get_tk_widget().pack(
            side=tk.TOP, fill=tk.BOTH, expand=True
        )

        # Summary text bar for Live NOAA forecasts
        self.summary_frame = tk.Frame(canvas_frame, bg=BG_MID, pady=4, padx=14)
        self.summary_frame.pack(side=tk.TOP, fill=tk.X, pady=(4, 4))

        self.summary_lbl = tk.Label(
            self.summary_frame,
            text="No active forecast.",
            bg=BG_MID, fg=TEXT_DIM,
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W, justify=tk.LEFT
        )
        self.summary_lbl.pack(fill=tk.X)

        # Bottom row: toolbar on left, Export button on right
        bot = tk.Frame(canvas_frame, bg=BG_MID)
        bot.pack(side=tk.BOTTOM, fill=tk.X)

        toolbar = NavigationToolbar2Tk(self.canvas, bot)
        toolbar.configure(background=BG_MID)
        for child in toolbar.winfo_children():
            try:
                child["background"] = BG_MID
            except Exception:
                pass
            try:
                child["foreground"] = TEXT_MAIN
            except Exception:
                pass
        toolbar.update()
        toolbar.pack(side=tk.LEFT)

        tk.Button(
            bot,
            text="Export Graph as PNG",
            command=self._export_png,
            bg=YELLOW, fg=BG_DARK,
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT, padx=8, pady=2, cursor="hand2",
            activebackground=ORANGE,
        ).pack(side=tk.RIGHT, padx=8, pady=2)

    # =========================================================================
    # MODE SWITCHING
    # =========================================================================

    def _switch_mode(self):
        """
        Show the correct control strip and update placeholder text
        based on the selected mode. Cancels any active auto-refresh timer.
        """
        mode = self.mode_var.get()
        self._cancel_auto_refresh()
        self.auto_refresh_var.set(False)

        if mode == "Live NOAA Mode":
            self.replay_frame.pack_forget()
            self.live_frame.pack(fill=tk.X)
            self.summary_frame.pack(side=tk.TOP, fill=tk.X, pady=(4, 4))
            self._update_summary_panel()
            self.status_var.set(
                "Live NOAA Mode  --  "
                "Click 'Synchronize NOAA Data' to download recent data, "
                "then 'Predict Future'."
            )
        else:
            self.live_frame.pack_forget()
            self.replay_frame.pack(fill=tk.X)
            self.summary_frame.pack_forget()
            self.status_var.set(
                "Historical Replay Mode  --  "
                "Adjust the slider to pick a position in the 2024-2025 dataset, "
                "then click 'Run Replay'."
            )

        self._draw_placeholder()

    # =========================================================================
    # LIVE NOAA MODE
    # =========================================================================

    def _sync_noaa(self):
        """
        Download live NOAA data in a background thread.
        The UI remains responsive while the request is in flight.
        """
        self.sync_btn.config(state=tk.DISABLED, text="Synchronizing ...")
        self.status_var.set("Connecting to NOAA API ...")
        self.root.update()

        def _worker():
            try:
                df, msg = fetch_live_noaa()
                # Post result back to the Tkinter main thread
                self.root.after(0, lambda: self._on_sync_success(df, msg))
            except Exception as exc:
                err = str(exc)
                self.root.after(0, lambda: self._on_sync_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_sync_success(self, df, status_msg):
        """Called on the main thread after a successful NOAA sync."""
        self.live_df = df
        self.sync_btn.config(state=tk.NORMAL, text="Synchronize NOAA Data")
        self.status_var.set(f"Sync OK  --  {status_msg}")
        
        # Load and verify forecasts against the new self.live_df
        self._update_and_load_forecast()
        self._update_summary_panel()

        # Show plot
        self._plot_live(show_prediction=True)

    def _on_sync_error(self, err_msg):
        """Called on the main thread after a failed NOAA sync."""
        self.sync_btn.config(state=tk.NORMAL, text="Synchronize NOAA Data")
        self.status_var.set(f"Sync FAILED: {err_msg}")
        messagebox.showerror(
            "NOAA Sync Error",
            f"Could not download NOAA data:\n\n{err_msg}"
        )

    def _run_live_prediction(self):
        """
        Take the last SEQ_LEN real velocity values from the cached live_df
        and predict n_steps future points recursively.
        """
        if self.live_df is None:
            messagebox.showwarning(
                "No Data",
                "Please click 'Synchronize NOAA Data' first."
            )
            return

        # Parse horizon: "Next 10 Points" -> 10
        label   = self.live_horizon_var.get()
        n_steps = int(label.split()[1])

        velocities = self.live_df["velocity"].values
        if len(velocities) < SEQ_LEN:
            messagebox.showerror(
                "Insufficient Data",
                f"Need at least {SEQ_LEN} rows, have only {len(velocities)}.\n"
                "Re-sync to download more data."
            )
            return

        seed           = velocities[-SEQ_LEN:]   # last 50 real values
        seed_timestamps = self.live_df["timestamp"].values[-SEQ_LEN:]

        self.status_var.set(f"Predicting {n_steps} future point(s) ...")
        self.root.update()

        try:
            if n_steps == 1:
                predictions = predict_recursive(
                    self.model_1step, self.scaler_X_1step, seed, n_steps,
                    seed_timestamps=seed_timestamps,
                )
            else:
                predictions = predict_multistep(
                    self.model_10step, self.scaler_X_10step, self.scaler_y_10step, seed, seed_timestamps
                )
                if n_steps == 10:
                    persistence_pred = np.full(10, velocities[-1])
                    predictions = LIVE_BLEND_ALPHA * predictions + (1.0 - LIVE_BLEND_ALPHA) * persistence_pred
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            self.status_var.set("Prediction failed.")
            return

        last_real_val = float(velocities[-1])
        last_real_ts  = self.live_df["timestamp"].iloc[-1]
        first_pred    = float(predictions[0])

        if n_steps == 10:
            self.status_var.set(
                "Live 10-step forecast uses 85% model + 15% persistence damping."
            )
        else:
            self.status_var.set(
                f"Last real: {last_real_val:.2f} cm/s @ {last_real_ts} UTC  |  "
                f"Next predicted: {first_pred:.2f} cm/s  |  "
                f"Horizon: {n_steps} point(s)  ({n_steps * INTERVAL_MIN} min)"
            )

        # Save the new forecast to CSV
        model_used = "noaa_lstm.keras" if n_steps == 1 else "live_multistep_lstm.keras"
        forecast_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        forecast_created_at_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        last_real_timestamp_at_forecast = pd.to_datetime(self.live_df["timestamp"].iloc[-1])
        predicted_timestamps = [
            last_real_timestamp_at_forecast + timedelta(minutes=INTERVAL_MIN * (i + 1))
            for i in range(n_steps)
        ]

        new_rows = []
        for i, (pred_ts, pred_vel) in enumerate(zip(predicted_timestamps, predictions)):
            new_rows.append({
                "forecast_id": forecast_id,
                "forecast_created_at": forecast_created_at_str,
                "last_real_timestamp_at_forecast": str(last_real_timestamp_at_forecast),
                "predicted_timestamp": str(pred_ts),
                "predicted_velocity": float(pred_vel),
                "horizon_step": i + 1,
                "model_used": model_used,
                "actual_velocity": np.nan,
                "absolute_error": np.nan,
                "verified": False
            })
        new_df = pd.DataFrame(new_rows)
        
        if FORECAST_HISTORY_CSV.exists():
            try:
                existing_df = pd.read_csv(FORECAST_HISTORY_CSV)
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            except Exception:
                combined_df = new_df
        else:
            combined_df = new_df
            
        FORECAST_HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(FORECAST_HISTORY_CSV, index=False)

        # Update in-memory active forecast & summary panel
        self._update_and_load_forecast(force_id=forecast_id)
        self._update_summary_panel()

        self._plot_live(show_prediction=True)

    def _plot_live(self, show_prediction=True, predictions=None):
        """
        Draw the Live NOAA graph:
          - Blue line:  last SEQ_LEN real NOAA values up to forecast time
          - Red dashed: LSTM predicted future (if show_prediction=True)
          - Green solid: actual verified NOAA values matching the predictions
        X-axis shows real timestamps with 6-minute spacing for the forecast.
        """
        self.ax.clear()
        self.ax.set_facecolor(BG_DARK)

        fc = self.active_forecast

        if fc is None:
            # Show default: last SEQ_LEN real NOAA rows
            display = self.live_df.tail(SEQ_LEN).copy()
            real_ts = pd.to_datetime(display["timestamp"].values)
            real_vel = display["velocity"].values

            # Plot real values
            self.ax.plot(
                real_ts, real_vel,
                color=BLUE, linewidth=1.8, marker="o", markersize=3.5,
                label=f"Real NOAA  (last {SEQ_LEN} pts)",
            )
            
            if show_prediction and predictions is not None:
                # Fallback if no active_forecast but predictions is passed
                n_pred = len(predictions)
                if n_pred > 0:
                    last_ts = real_ts[-1]
                    future_ts = [
                        last_ts + timedelta(minutes=INTERVAL_MIN * (i + 1))
                        for i in range(n_pred)
                    ]
                    conn_ts = [last_ts] + future_ts
                    conn_vel = [real_vel[-1]] + list(predictions)
                    self.ax.plot(
                        conn_ts, conn_vel,
                        color=RED, linewidth=1.8, marker="s", markersize=4,
                        linestyle="--",
                        label=f"LSTM Predicted  ({n_pred} pts)",
                    )
                    self.ax.axvspan(last_ts, future_ts[-1], alpha=0.09, color=RED)
                    self.ax.axvline(last_ts, color=TEXT_DIM, linewidth=1, linestyle=":", alpha=0.7)
        else:
            # We have an active forecast!
            last_real_ts = pd.to_datetime(fc["last_real_timestamp_at_forecast"])

            # Filter live_df up to last_real_ts
            def to_naive_utc(dt_val):
                d = pd.to_datetime(dt_val)
                return d.tz_convert("UTC").tz_localize(None) if d.tzinfo is not None else d.tz_localize(None)

            last_real_ts_naive = to_naive_utc(last_real_ts)
            live_df_temp = self.live_df.copy()
            live_df_temp["dt_naive"] = pd.to_datetime(live_df_temp["timestamp"]).apply(to_naive_utc)

            display = live_df_temp[live_df_temp["dt_naive"] <= last_real_ts_naive].tail(SEQ_LEN)
            if len(display) == 0:
                display = self.live_df.tail(SEQ_LEN)

            real_ts = pd.to_datetime(display["timestamp"].values)
            real_vel = display["velocity"].values

            # 1. Plot real values up to forecast time as BLUE
            self.ax.plot(
                real_ts, real_vel,
                color=BLUE, linewidth=1.8, marker="o", markersize=3.5,
                label=f"Real NOAA  (past input, {len(display)} pts)",
            )

            # 2. Plot red forecast
            pred_ts = pd.to_datetime(fc["predicted_timestamps"])
            pred_vel = fc["predicted_velocities"]
            n_pred = len(pred_vel)

            if len(real_ts) > 0:
                conn_ts = [real_ts[-1]] + list(pred_ts)
                conn_vel = [real_vel[-1]] + list(pred_vel)
                last_ts = real_ts[-1]
            else:
                conn_ts = list(pred_ts)
                conn_vel = list(pred_vel)
                last_ts = pred_ts[0] if len(pred_ts) > 0 else None

            self.ax.plot(
                conn_ts, conn_vel,
                color=RED, linewidth=1.8, marker="s", markersize=4,
                linestyle="--",
                label=f"LSTM Predicted  ({n_pred} pts)",
            )

            # Shading over prediction zone
            if len(pred_ts) > 0 and last_ts is not None:
                self.ax.axvspan(
                    last_ts, pred_ts[-1],
                    alpha=0.09, color=RED,
                )
                self.ax.axvline(
                    last_ts, color=TEXT_DIM, linewidth=1,
                    linestyle=":", alpha=0.7,
                )

            # 3. Plot green actual NOAA values that arrived later and match predictions
            actual_vels = fc.get("actual_velocities", None)
            verified_mask = fc.get("verified", None)

            if actual_vels is not None and verified_mask is not None:
                green_indices = [i for i, v in enumerate(verified_mask) if v]
                if len(green_indices) > 0:
                    green_ts = [pred_ts[i] for i in green_indices]
                    green_vel = [actual_vels[i] for i in green_indices]

                    self.ax.plot(
                        green_ts, green_vel,
                        color=GREEN, linewidth=1.8, marker="o", markersize=4,
                        linestyle="-",
                        label=f"Verified Actuals  ({len(green_ts)} pts)",
                        zorder=6
                    )

        self.ax.set_title(
            "Live NOAA Mode  --  CB1401 Current Velocity Forecast",
            color="white", fontsize=12, pad=10,
        )
        self.ax.set_xlabel("Time (UTC)", color=TEXT_MAIN, fontsize=10)
        self.ax.set_ylabel("Velocity (cm/s)", color=TEXT_MAIN, fontsize=10)
        self.ax.tick_params(colors=TEXT_MAIN)
        self.ax.spines[:].set_color("#45475a")
        self.ax.legend(
            facecolor=BG_LIGHT, labelcolor=TEXT_MAIN,
            fontsize=9, framealpha=0.85,
        )
        self.ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)

        self.fig.autofmt_xdate(rotation=28, ha="right")
        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    # =========================================================================
    # AUTO-REFRESH
    # =========================================================================

    def _toggle_auto_refresh(self):
        """Enable or disable the 60-second auto-refresh cycle."""
        if self.auto_refresh_var.get():
            self._schedule_auto_refresh()
            self.status_var.set(
                "Auto Refresh ON -- NOAA data will sync every 60 seconds."
            )
        else:
            self._cancel_auto_refresh()
            self.status_var.set("Auto Refresh OFF.")

    def _schedule_auto_refresh(self):
        """Queue the next refresh tick 60 000 ms from now."""
        self._auto_job = self.root.after(60_000, self._auto_refresh_tick)

    def _cancel_auto_refresh(self):
        """Cancel any pending auto-refresh timer."""
        if self._auto_job is not None:
            self.root.after_cancel(self._auto_job)
            self._auto_job = None

    def _auto_refresh_tick(self):
        """Called by the timer. Re-syncs NOAA data and reschedules."""
        if self.auto_refresh_var.get():
            self._sync_noaa()               # trigger a fresh download
            self._schedule_auto_refresh()   # queue the next tick

    # =========================================================================
    # HISTORICAL REPLAY MODE
    # =========================================================================

    def _run_replay(self):
        """
        Historical Replay:
          1. Read slider position -> start_idx
          2. Seed window  = velocities[start_idx - SEQ_LEN : start_idx]  (50 pts)
          3. Predict n_steps future points recursively with the LSTM
          4. Actual future = velocities[start_idx : start_idx + n_steps]
          5. Plot all three series on an integer step x-axis
          6. Report MAE, RMSE

        x-axis positions:
          -50 to -1  : known past (seed window)
           0 to n-1  : future zone (actual AND predicted, plotted separately)
        """
        n_steps   = int(self.replay_horizon_var.get())
        start_idx = int(self.replay_idx_var.get())

        velocities = self.hist_df["velocity"].values

        # ── Validate bounds ──────────────────────────────────────────────────
        if start_idx < SEQ_LEN:
            messagebox.showerror(
                "Invalid Index",
                f"Start index must be >= {SEQ_LEN}.\n"
                f"Current slider value: {start_idx}"
            )
            return
        if start_idx + n_steps > len(velocities) - 1:
            messagebox.showwarning(
                "Near End of Dataset",
                f"Not enough future rows for {n_steps} point(s) "
                f"starting at index {start_idx}.\n"
                "Move the slider left or reduce the horizon."
            )
            return

        # ── Extract seed window and actual future ────────────────────────────
        # seed:          the 50 real values BEFORE start_idx  (input to model)
        # actual_future: the real values FROM start_idx onward (ground truth)
        seed           = velocities[start_idx - SEQ_LEN : start_idx]
        actual_future  = velocities[start_idx : start_idx + n_steps]
        seed_timestamps = self.hist_df["timestamp"].values[start_idx - SEQ_LEN : start_idx]

        self.status_var.set(
            f"Running replay  (index {start_idx}, horizon {n_steps}) ..."
        )
        self.root.update()

        try:
            # Prediction: model sees only the seed window,
            # never touches actual_future values.
            if n_steps == 1:
                predictions = predict_recursive(
                    self.model_1step, self.scaler_X_1step, seed, n_steps,
                    seed_timestamps=seed_timestamps,
                )
            else:
                predictions = predict_multistep(
                    self.model_10step, self.scaler_X_10step, self.scaler_y_10step, seed, seed_timestamps
                )
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            self.status_var.set("Replay failed.")
            return

        # ── Debug output (printed to console on every Run Replay click) ───────
        print()
        print("=" * 52)
        print("  REPLAY DEBUG")
        print("=" * 52)
        print(f"  selected_index         : {start_idx}")
        print(f"  last known real value  : {seed[-1]:.4f} cm/s  (x = -1)")
        print(f"  first actual future    : {actual_future[0]:.4f} cm/s  (x =  0)")
        print(f"  first predicted future : {predictions[0]:.4f} cm/s  (x =  0)")
        print(f"  horizon                : {n_steps} point(s)")
        print("=" * 52)

        # ── Compute error metrics ────────────────────────────────────────────
        mae  = float(mean_absolute_error(actual_future, predictions))
        rmse = float(sqrt(mean_squared_error(actual_future, predictions)))

        self.status_var.set(
            f"Replay OK  |  Index: {start_idx}  |  "
            f"Horizon: {n_steps} pts  |  "
            f"MAE: {mae:.4f} cm/s  |  RMSE: {rmse:.4f} cm/s"
        )

        self._plot_replay(
            seed          = seed,
            actual_future = actual_future,
            predictions   = predictions,
            start_idx     = start_idx,
            n_steps       = n_steps,
            mae           = mae,
            rmse          = rmse,
        )

    def _plot_replay(self, seed, actual_future, predictions,
                     start_idx, n_steps, mae, rmse):
        """
        Draw the Historical Replay graph using an INTEGER step x-axis.

        x-axis layout:
          -50 to -1  : known past (seed window)  -- blue solid line
              0      : prediction boundary        -- vertical dashed marker
           0 to n-1  : future zone                -- green (actual) + red (predicted)

        For horizon = 1:
          Only a single point exists at x = 0 for each of actual and
          predicted.  Lines are suppressed; only large markers are drawn
          so the two values are always visually distinct.
        """
        self.ax.clear()
        self.ax.set_facecolor(BG_DARK)

        # ── Integer x positions ──────────────────────────────────────────────
        x_past   = list(range(-SEQ_LEN, 0))    # [-50, -49, ..., -1]
        x_future = list(range(n_steps))         # [0, 1, ..., n_steps-1]

        # ── Known past (seed window) ─────────────────────────────────────────
        # Solid blue line from x=-50 to x=-1.
        self.ax.plot(
            x_past, seed,
            color=BLUE, linewidth=1.7, marker="o", markersize=2.5,
            label=f"Known Past  ({SEQ_LEN} steps, x = -{SEQ_LEN} to -1)",
        )

        # ── Thin dotted bridge from last known to first future ───────────────
        # These are visual guides only -- drawn behind the data markers.
        # They do NOT add actual_future[0] to the known-past series or
        # predictions[0] to the actual-future series.
        self.ax.plot(
            [-1, 0], [seed[-1], actual_future[0]],
            color=GREEN, linewidth=0.8, linestyle=":", alpha=0.55,
        )
        self.ax.plot(
            [-1, 0], [seed[-1], predictions[0]],
            color=RED, linewidth=0.8, linestyle=":", alpha=0.55,
        )

        # ── Choose line style and marker size based on horizon ───────────────
        # For horizon = 1 there is only one future point per series.
        # Suppress the connecting line ('none') and use large markers so
        # the two values cannot visually merge into one line segment.
        if n_steps == 1:
            actual_linestyle = "none"    # marker only -- no line between points
            pred_linestyle   = "none"
            actual_msize     = 9         # larger so a single dot is clearly visible
            pred_msize       = 9
        else:
            actual_linestyle = "-"
            pred_linestyle   = "--"
            actual_msize     = 4
            pred_msize       = 4

        # ── Actual future (ground truth) ─────────────────────────────────────
        # Plotted independently -- never shares points with the seed series.
        self.ax.plot(
            x_future, actual_future,
            color=GREEN,
            linewidth=1.7,
            marker="o",
            markersize=actual_msize,
            linestyle=actual_linestyle,
            label=f"Actual Future  ({n_steps} pt{'s' if n_steps > 1 else ''},  x = 0{'..'+str(n_steps-1) if n_steps > 1 else ''})",
            zorder=4,
        )

        # ── LSTM predicted future ────────────────────────────────────────────
        # Plotted independently -- model saw only the seed window.
        # actual_future values are NEVER used here.
        self.ax.plot(
            x_future, predictions,
            color=RED,
            linewidth=1.7,
            marker="s",
            markersize=pred_msize,
            linestyle=pred_linestyle,
            label=f"LSTM Predicted  ({n_steps} pt{'s' if n_steps > 1 else ''},  x = 0{'..'+str(n_steps-1) if n_steps > 1 else ''})",
            zorder=5,
        )

        # ── Prediction boundary line at x = 0 ────────────────────────────────
        self.ax.axvline(
            x=0, color=TEXT_DIM, linewidth=1.2,
            linestyle="--", alpha=0.8,
            label="Prediction Start  (x = 0)",
        )

        # Light shading over the future zone
        self.ax.axvspan(
            -0.5, n_steps - 0.5,
            alpha=0.07, color=YELLOW,
        )

        # ── Axis labels and formatting ────────────────────────────────────────
        # Title carries key metrics so they are preserved in any PNG export.
        self.ax.set_title(
            f"Historical Replay  --  Index: {start_idx}  |  "
            f"MAE: {mae:.4f}  |  RMSE: {rmse:.4f} cm/s  |  "
            f"Points: {n_steps}",
            color="white", fontsize=11, pad=10,
        )
        self.ax.set_xlabel(
            "Step  (0 = first forecast point, negative = known past)",
            color=TEXT_MAIN, fontsize=10,
        )
        self.ax.set_ylabel("Velocity (cm/s)", color=TEXT_MAIN, fontsize=10)
        self.ax.tick_params(colors=TEXT_MAIN)
        self.ax.spines[:].set_color("#45475a")
        self.ax.legend(
            facecolor=BG_LIGHT, labelcolor=TEXT_MAIN,
            fontsize=9, framealpha=0.85,
        )
        self.ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    # =========================================================================
    # SHARED UTILITIES
    # =========================================================================

    def _draw_placeholder(self):
        """
        Show a helpful hint message on the empty canvas whenever the mode
        changes or the app first starts.
        """
        self.ax.clear()
        self.ax.set_facecolor(BG_DARK)
        mode = self.mode_var.get()
        if mode == "Live NOAA Mode":
            msg = (
                "Live NOAA Mode\n\n"
                "1. Click  'Synchronize NOAA Data'  to fetch live CB1401 data.\n"
                "2. Choose a prediction horizon (1 / 10 / 20 points).\n"
                "3. Click  'Predict Future'  to run the LSTM model."
            )
        else:
            msg = (
                "Historical Replay Mode\n\n"
                "1. Move the slider to choose a position in the 2024-2025 dataset.\n"
                "2. Choose a prediction horizon (1 / 10 / 20 points).\n"
                "3. Click  'Run Replay'  to compare LSTM vs actual values."
            )
        self.ax.text(
            0.5, 0.5, msg,
            transform=self.ax.transAxes,
            ha="center", va="center",
            fontsize=12, color="#6c7086",
            fontstyle="italic", multialignment="center",
        )
        self.ax.axis("off")
        self.canvas.draw()

    def _update_and_load_forecast(self, force_id=None):
        """
        Reload FORECAST_HISTORY_CSV if it exists.
        Verify predicted_timestamp values against self.live_df, update CSV, and set active_forecast.
        """
        if not FORECAST_HISTORY_CSV.exists():
            self.active_forecast = None
            return

        try:
            df = pd.read_csv(FORECAST_HISTORY_CSV)
            if len(df) == 0:
                self.active_forecast = None
                return

            # Normalize helper
            def to_naive_utc(dt_val):
                d = pd.to_datetime(dt_val)
                return d.tz_convert("UTC").tz_localize(None) if d.tzinfo is not None else d.tz_localize(None)

            # Match actual values if live_df is loaded
            if self.live_df is not None and len(self.live_df) > 0:
                noaa_df = self.live_df.copy()
                noaa_df["normalized_ts"] = noaa_df["timestamp"].apply(to_naive_utc)
                noaa_lookup = dict(zip(noaa_df["normalized_ts"], noaa_df["velocity"]))

                updated_any = False
                for idx, row in df.iterrows():
                    if not row.get("verified", False) or pd.isna(row.get("actual_velocity", np.nan)):
                        pred_ts = pd.to_datetime(row["predicted_timestamp"])
                        pred_ts_normalized = to_naive_utc(pred_ts)
                        if pred_ts_normalized in noaa_lookup:
                            actual_vel = float(noaa_lookup[pred_ts_normalized])
                            pred_vel = float(row["predicted_velocity"])
                            df.at[idx, "actual_velocity"] = actual_vel
                            df.at[idx, "absolute_error"] = abs(actual_vel - pred_vel)
                            df.at[idx, "verified"] = True
                            updated_any = True

                if updated_any:
                    df.to_csv(FORECAST_HISTORY_CSV, index=False)

            # Determine which forecast_id to load
            if force_id is not None:
                fid = force_id
            else:
                if self.active_forecast is not None:
                    fid = self.active_forecast["forecast_id"]
                else:
                    fid = df["forecast_id"].iloc[-1]

            sub = df[df["forecast_id"] == fid].copy()
            if len(sub) > 0:
                self.active_forecast = {
                    "forecast_id": fid,
                    "forecast_created_at": sub["forecast_created_at"].iloc[0],
                    "last_real_timestamp_at_forecast": pd.to_datetime(sub["last_real_timestamp_at_forecast"].iloc[0]),
                    "predicted_timestamps": pd.to_datetime(sub["predicted_timestamp"].values),
                    "predicted_velocities": sub["predicted_velocity"].values,
                    "horizon": len(sub),
                    "model_used": sub["model_used"].iloc[0],
                    "actual_velocities": sub["actual_velocity"].values,
                    "verified": sub["verified"].values,
                    "absolute_errors": sub["absolute_error"].values,
                }
            else:
                self.active_forecast = None
        except Exception as e:
            print(f"Error in _update_and_load_forecast: {e}")

    def _update_summary_panel(self):
        """Update self.summary_lbl with active forecast stats."""
        fc = self.active_forecast
        if fc is None:
            self.summary_lbl.config(
                text="No active forecast. Click 'Predict Future' to start forecasting.",
                fg=TEXT_DIM
            )
            return

        created_at = fc.get("forecast_created_at", "N/A")
        horizon = fc.get("horizon", 0)
        verified = fc.get("verified", [])
        absolute_errors = fc.get("absolute_errors", [])
        predicted_timestamps = fc.get("predicted_timestamps", [])

        verified_count = sum(1 for v in verified if v)
        valid_errors = [e for e, v in zip(absolute_errors, verified) if v and not pd.isna(e)]
        if len(valid_errors) > 0:
            avg_ae = sum(valid_errors) / len(valid_errors)
            avg_ae_str = f"{avg_ae:.4f} cm/s"
        else:
            avg_ae_str = "N/A"

        verified_indices = [i for i, v in enumerate(verified) if v]
        if len(verified_indices) > 0:
            latest_ts = str(predicted_timestamps[verified_indices[-1]])
        else:
            latest_ts = "N/A"

        text = (
            f"Forecast Created At: {created_at}  |  "
            f"Horizon: {horizon} pts ({horizon * INTERVAL_MIN} min)  |  "
            f"Verified Points: {verified_count} / {horizon}  |  "
            f"Avg Absolute Error: {avg_ae_str}  |  "
            f"Latest Verified: {latest_ts}"
        )
        self.summary_lbl.config(text=text, fg=GREEN if verified_count > 0 else TEXT_MAIN)

    def _clear_current_forecast(self):
        """Clear active forecast and redraw."""
        self.active_forecast = None
        self._update_summary_panel()
        if self.live_df is not None:
            self._plot_live(show_prediction=True)
        else:
            self._draw_placeholder()
        self.status_var.set("Current forecast cleared from screen.")

    def _export_png(self):
        """Save the current figure to a PNG file chosen by the user."""
        mode     = self.mode_var.get().replace(" ", "_")
        filepath = filedialog.asksaveasfilename(
            title="Export Graph as PNG",
            initialfile=f"aquaroute_{mode}.png",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")],
        )
        if not filepath:
            return   # user cancelled
        self.fig.savefig(
            filepath, dpi=150, bbox_inches="tight",
            facecolor=self.fig.get_facecolor(),
        )
        messagebox.showinfo("Exported", f"Graph saved to:\n{filepath}")
        print(f"Graph exported -> {filepath}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    print("=" * 55)
    print("  AquaRoute AI - Live Demo")
    print("=" * 55)
    print()
    print("Loading resources (models, scalers, historical data) ...")
    print()

    # ── Load models ──────────────────────────────────────────────────────────
    try:
        path_1 = Path("models/noaa_lstm.keras")
        if not path_1.exists():
            raise FileNotFoundError(f"Trained one-step model not found: {path_1}")
        print(f"  Loading one-step model from {path_1} ...")
        model_1step = tf.keras.models.load_model(path_1)

        path_10 = Path("models/live_multistep_lstm.keras")
        if not path_10.exists():
            raise FileNotFoundError(f"Trained multi-step model not found: {path_10}")
        print(f"  Loading multi-step model from {path_10} ...")
        model_10step = tf.keras.models.load_model(path_10)
    except Exception as exc:
        _fatal(exc)
        return

    # ── Build scalers ────────────────────────────────────────────────────────
    try:
        scaler_X_1step, scaler_X_10step, scaler_y_10step = build_scalers_from_training_data()
    except Exception as exc:
        _fatal(exc)
        return

    # ── Load historical data ──────────────────────────────────────────────────
    try:
        hist_df = load_historical_dataframe()
        print(f"  Historical data: {len(hist_df):,} rows loaded.")
    except Exception as exc:
        _fatal(exc)
        return

    # ── Load metrics JSON ─────────────────────────────────────────────────────
    metrics_1step = load_metrics_1step()
    metrics_10step = load_metrics_10step()

    print()
    print("All resources ready. Launching UI ...")
    print("=" * 55)

    # ── Launch Tkinter ───────────────────────────────────────────────────────
    root = tk.Tk()
    LiveDemoApp(
        root,
        model_1step=model_1step,
        model_10step=model_10step,
        scaler_X_1step=scaler_X_1step,
        scaler_X_10step=scaler_X_10step,
        scaler_y_10step=scaler_y_10step,
        metrics_1step=metrics_1step,
        metrics_10step=metrics_10step,
        hist_df=hist_df
    )
    root.mainloop()


def _fatal(exc):
    """Show a startup error popup then exit."""
    print(f"FATAL: {exc}")
    tmp = tk.Tk()
    tmp.withdraw()
    messagebox.showerror("AquaRoute AI - Startup Error", str(exc))
    tmp.destroy()


if __name__ == "__main__":
    main()
