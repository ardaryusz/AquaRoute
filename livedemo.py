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

NOAA_URL     = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NOAA_STATION = "cb1401"
VELOCITY_BIN = 40          # only bin present in training data

INTERVAL_MIN = 6           # 6-minute spacing between NOAA prediction rows

# ── Feature list (must match train.py exactly) ───────────────────────────────
FEATURES = [
    "velocity",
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

def load_model_once():
    """
    Load the trained LSTM from models/noaa_lstm.keras.
    Raises FileNotFoundError if the file is missing.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run train.py first."
        )
    print(f"  Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("  Model ready.")
    return model


def build_scaler_from_training_data():
    """
    Recreate scaler_X by fitting a MinMaxScaler on the TRAINING portion
    (first 80 %) of data_2425_nns.csv with all 5 features.

    This mirrors the exact procedure in train.py:
      - Load CSV, strip headers, rename columns
      - Sort chronologically, drop NaN velocity
      - Engineer cyclic time features (hour_sin/cos, day_of_year_sin/cos)
      - 80 / 20 chronological split
      - Fit scaler on training portion of ALL 5 columns

    Returns:
      scaler_X  -- MinMaxScaler fitted on 5-column training features
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}"
        )
    print(f"  Building scaler from {DATA_PATH} ...")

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

    # Engineer cyclic time features (identical to train.py Step 3)
    hour_frac = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * math.pi * hour_frac / 24.0)
    df["hour_cos"] = np.cos(2 * math.pi * hour_frac / 24.0)

    day_of_year = df["timestamp"].dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * math.pi * day_of_year / 365.25)
    df["day_of_year_cos"] = np.cos(2 * math.pi * day_of_year / 365.25)

    # 80 / 20 chronological split -- identical to train.py
    features_raw   = df[FEATURES].values          # shape (N, 5)
    split_idx      = int(len(features_raw) * 0.80)
    train_features = features_raw[:split_idx]     # only these rows used to fit

    scaler_X = MinMaxScaler()
    scaler_X.fit(train_features)
    v_min = train_features[:, 0].min()
    v_max = train_features[:, 0].max()
    print(f"  Scaler fitted on {split_idx:,} training rows, {len(FEATURES)} features "
          f"(velocity range: [{v_min:.1f}, {v_max:.1f}] cm/s).")
    return scaler_X


def load_metrics_json():
    """Return the dict from models/metrics.json, or {} if not found."""
    if not METRICS_JSON.exists():
        return {}
    with open(METRICS_JSON, "r") as f:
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

    The trained model was updated to accept 5 features per timestep:
      [velocity, hour_sin, hour_cos, day_of_year_sin, day_of_year_cos]

    Because the prediction is autoregressive, future timestamps must be
    estimated.  The seed window's last timestamp is used as an anchor;
    each future step is advanced by INTERVAL_MIN minutes.

    Steps for each future point:
      1. Take the last SEQ_LEN rows from the rolling feature window.
      2. Reshape to (1, SEQ_LEN, 5) and feed into the LSTM.
      3. Inverse-transform the scaled prediction -> real cm/s.
      4. Compute the timestamp for the next step (anchor + step * INTERVAL_MIN).
      5. Compute cyclic time features for the new timestamp.
      6. Append [pred_scaled, h_sin, h_cos, d_sin, d_cos] to the window.

    Args:
      model               -- loaded Keras LSTM (input shape: (None, 50, 5))
      scaler_X            -- MinMaxScaler fitted on 5-column training features
      seed_velocities_raw -- numpy array, shape (SEQ_LEN,), real cm/s
      n_steps             -- int, number of future points to predict
      seed_timestamps     -- optional pandas DatetimeIndex / array (SEQ_LEN,)
                             for the seed window; if None, a synthetic sequence
                             anchored at 2000-01-01 00:00 UTC is used (the
                             cyclic features will be consistent but arbitrary).

    Returns:
      numpy array, shape (n_steps,), predicted velocity in real cm/s
    """
    import pandas as _pd

    n_features = len(FEATURES)   # 5

    # ── Build the seed feature matrix (SEQ_LEN x 5) ─────────────────────────
    # If caller does not supply timestamps, fabricate a plausible sequence
    # anchored far enough in the past that the first future step lands at a
    # well-defined point in the cyclic calendar.
    if seed_timestamps is None:
        anchor = _pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
        seed_timestamps = [
            anchor + timedelta(minutes=INTERVAL_MIN * i)
            for i in range(SEQ_LEN)
        ]
    seed_timestamps = _pd.to_datetime(seed_timestamps)

    # Compute cyclic features for each seed row
    seed_rows = []
    for vel, ts in zip(seed_velocities_raw, seed_timestamps):
        h   = ts.hour + ts.minute / 60.0
        doy = ts.dayofyear
        seed_rows.append([
            vel,
            math.sin(2 * math.pi * h / 24.0),
            math.cos(2 * math.pi * h / 24.0),
            math.sin(2 * math.pi * doy / 365.25),
            math.cos(2 * math.pi * doy / 365.25),
        ])
    seed_matrix_raw = np.array(seed_rows, dtype=np.float32)  # (SEQ_LEN, 5)

    # Scale all 5 seed columns with the 5-column scaler_X
    seed_matrix_scaled = scaler_X.transform(seed_matrix_raw)  # (SEQ_LEN, 5)

    # Use a list-of-rows for easy appending during the autoregressive loop
    window = seed_matrix_scaled.tolist()   # list of SEQ_LEN lists each len 5

    # Anchor timestamp for computing future time features
    last_ts = seed_timestamps[-1]

    predictions_scaled = []

    for step in range(n_steps):
        # Build model input: shape (1, SEQ_LEN, 5)
        x = np.array(
            window[-SEQ_LEN:], dtype=np.float32
        ).reshape(1, SEQ_LEN, n_features)

        # Single-step prediction (scaled velocity only; model output is 1-D)
        pred_scaled = float(model.predict(x, verbose=0)[0, 0])
        predictions_scaled.append(pred_scaled)

        # Compute next timestamp (INTERVAL_MIN minutes after the last used ts)
        next_ts = last_ts + timedelta(minutes=INTERVAL_MIN * (step + 1))
        h_next  = next_ts.hour + next_ts.minute / 60.0
        doy_next = next_ts.dayofyear

        # Cyclic time features for the new step (in raw, unscaled space)
        h_sin  = math.sin(2 * math.pi * h_next / 24.0)
        h_cos  = math.cos(2 * math.pi * h_next / 24.0)
        d_sin  = math.sin(2 * math.pi * doy_next / 365.25)
        d_cos  = math.cos(2 * math.pi * doy_next / 365.25)

        # Scale the new row: build a (1, 5) dummy with the raw values,
        # transform it with scaler_X, then append to the rolling window.
        new_row_raw = np.array(
            [[0.0, h_sin, h_cos, d_sin, d_cos]], dtype=np.float32
        )
        # Velocity column is already in scaled space from the prediction;
        # override col 0 after transform with pred_scaled directly.
        new_row_scaled = scaler_X.transform(new_row_raw)   # (1, 5)
        new_row_scaled[0, 0] = pred_scaled                 # replace velocity col
        window.append(new_row_scaled[0].tolist())

    # Inverse-transform all predicted (scaled) velocity values back to cm/s.
    # Build a (n_steps, 5) dummy; velocity scaler only reads column 0.
    dummy = np.zeros((len(predictions_scaled), n_features), dtype=np.float32)
    dummy[:, 0] = predictions_scaled
    preds_real = scaler_X.inverse_transform(dummy)[:, 0]

    return preds_real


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
      self.model    -- loaded Keras LSTM (never reloaded)
      self.scaler_X -- MinMaxScaler fitted on training portion
      self.metrics  -- dict from metrics.json
      self.hist_df  -- full historical DataFrame for Replay mode
      self.live_df  -- cached live NOAA DataFrame (None until first sync)
    """

    def __init__(self, root, model, scaler_X, metrics, hist_df):
        self.root     = root
        self.model    = model
        self.scaler_X = scaler_X
        self.metrics  = metrics
        self.hist_df  = hist_df
        self.live_df  = None          # filled after first NOAA sync
        self._auto_job = None         # handle for root.after() auto-refresh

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

        # Show placeholder and activate the default mode
        self._switch_mode()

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

        info_rows = [
            ("Model",         "NOAA LSTM  (64 units, 50-step window)"),
            ("Training Data", "2024-2025  NOAA CB1401  (175,440 rows)"),
            ("Input",         "Previous 50 velocity values  (cm/s)"),
            ("Output",        "Next-step velocity forecast  (cm/s)"),
        ]
        for lbl, val in info_rows:
            row = tk.Frame(left, bg=BG_MID)
            row.pack(anchor=tk.W)
            tk.Label(row, text=f"{lbl}: ", bg=BG_MID, fg=TEXT_DIM,
                     font=("Segoe UI", 9)).pack(side=tk.LEFT)
            tk.Label(row, text=val, bg=BG_MID, fg=TEXT_MAIN,
                     font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        # ── Right: metrics summary ────────────────────────────────────────────
        right = tk.Frame(panel, bg=BG_MID)
        right.pack(side=tk.RIGHT)

        tk.Label(
            right, text="Evaluation Metrics  (2024-2025 held-out test set)",
            bg=BG_MID, fg=TEXT_DIM, font=("Segoe UI", 9, "italic")
        ).pack(anchor=tk.E)

        m = self.metrics
        def _fmt(key):
            v = m.get(key)
            return f"{v:.4f}" if isinstance(v, float) else "N/A"

        metric_rows = [
            ("LSTM MAE",      _fmt("lstm_mae"),      GREEN),
            ("LSTM RMSE",     _fmt("lstm_rmse"),      GREEN),
            ("Baseline MAE",  _fmt("baseline_mae"),   ORANGE),
            ("Baseline RMSE", _fmt("baseline_rmse"),  ORANGE),
        ]
        for lbl, val, color in metric_rows:
            row = tk.Frame(right, bg=BG_MID)
            row.pack(anchor=tk.E)
            tk.Label(row, text=f"{lbl}: ", bg=BG_MID, fg=TEXT_DIM,
                     font=("Segoe UI", 9)).pack(side=tk.LEFT)
            tk.Label(row, text=val, bg=BG_MID, fg=color,
                     font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        beats = m.get("lstm_beats_baseline", False)
        beat_lbl = "LSTM beats baseline: YES" if beats else "LSTM beats baseline: NO"
        tk.Label(right, text=beat_lbl, bg=BG_MID,
                 fg=GREEN if beats else RED,
                 font=("Segoe UI", 9, "bold")).pack(anchor=tk.E, pady=(2, 0))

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
        ttk.Combobox(
            self.live_frame,
            textvariable=self.live_horizon_var,
            values=["Next 1 Point", "Next 10 Points", "Next 20 Points"],
            state="readonly", width=16, font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, padx=(0, 12))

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
        ttk.Combobox(
            self.replay_frame,
            textvariable=self.replay_horizon_var,
            values=["1", "10", "20"],
            state="readonly", width=6, font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, padx=(0, 12))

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
            self.status_var.set(
                "Live NOAA Mode  --  "
                "Click 'Synchronize NOAA Data' to download recent data, "
                "then 'Predict Future'."
            )
        else:
            self.live_frame.pack_forget()
            self.replay_frame.pack(fill=tk.X)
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
        # Show the last 50 real values immediately (no prediction yet)
        self._plot_live(show_prediction=False)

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
            predictions = predict_recursive(
                self.model, self.scaler_X, seed, n_steps,
                seed_timestamps=seed_timestamps,
            )
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            self.status_var.set("Prediction failed.")
            return

        last_real_val = float(velocities[-1])
        last_real_ts  = self.live_df["timestamp"].iloc[-1]
        first_pred    = float(predictions[0])

        self.status_var.set(
            f"Last real: {last_real_val:.2f} cm/s @ {last_real_ts} UTC  |  "
            f"Next predicted: {first_pred:.2f} cm/s  |  "
            f"Horizon: {n_steps} point(s)  ({n_steps * INTERVAL_MIN} min)"
        )
        self._plot_live(show_prediction=True, predictions=predictions)

    def _plot_live(self, show_prediction=False, predictions=None):
        """
        Draw the Live NOAA graph:
          - Blue line:  last SEQ_LEN real NOAA values
          - Red dashed: LSTM predicted future (if show_prediction=True)
        X-axis shows real timestamps with 6-minute spacing for the forecast.
        """
        self.ax.clear()
        self.ax.set_facecolor(BG_DARK)

        # Show only the last SEQ_LEN real rows for readability
        display = self.live_df.tail(SEQ_LEN).copy()
        real_ts  = pd.to_datetime(display["timestamp"].values)
        real_vel = display["velocity"].values

        # Build future timestamps (6-min spacing after the last real point)
        last_ts     = real_ts[-1]
        n_pred      = len(predictions) if predictions is not None else 0
        future_ts   = [
            last_ts + timedelta(minutes=INTERVAL_MIN * (i + 1))
            for i in range(n_pred)
        ]

        # Plot real values
        self.ax.plot(
            real_ts, real_vel,
            color=BLUE, linewidth=1.8, marker="o", markersize=3.5,
            label=f"Real NOAA  (last {SEQ_LEN} pts)",
        )

        if show_prediction and predictions is not None and n_pred > 0:
            # Connect last real point to first prediction for a continuous line
            conn_ts  = [last_ts] + future_ts
            conn_vel = [real_vel[-1]] + list(predictions)
            self.ax.plot(
                conn_ts, conn_vel,
                color=RED, linewidth=1.8, marker="s", markersize=4,
                linestyle="--",
                label=f"LSTM Predicted  ({n_pred} pts, "
                      f"{n_pred * INTERVAL_MIN} min ahead)",
            )
            # Light shading over the prediction zone
            self.ax.axvspan(
                last_ts, future_ts[-1],
                alpha=0.09, color=RED,
            )
            # Vertical divider at the prediction boundary
            self.ax.axvline(
                last_ts, color=TEXT_DIM, linewidth=1,
                linestyle=":", alpha=0.7,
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
            # Recursive prediction: model sees only the seed window,
            # never touches actual_future values.
            predictions = predict_recursive(
                self.model, self.scaler_X, seed, n_steps,
                seed_timestamps=seed_timestamps,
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
    print("Loading resources (model, scaler, historical data) ...")
    print()

    # ── Load everything before creating the window ───────────────────────────
    # Any failure here shows a popup then exits cleanly.

    try:
        model = load_model_once()
    except FileNotFoundError as exc:
        _fatal(exc)
        return

    try:
        scaler_X = build_scaler_from_training_data()
    except FileNotFoundError as exc:
        _fatal(exc)
        return

    try:
        hist_df = load_historical_dataframe()
        print(f"  Historical data: {len(hist_df):,} rows loaded.")
    except FileNotFoundError as exc:
        _fatal(exc)
        return

    metrics = load_metrics_json()

    print()
    print("All resources ready. Launching UI ...")
    print("=" * 55)

    # ── Launch Tkinter ───────────────────────────────────────────────────────
    root = tk.Tk()
    LiveDemoApp(root, model, scaler_X, metrics, hist_df)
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
