"""
results_viewer.py -- AquaRoute AI Results Viewer
===================================================
Visualize saved LSTM model results using Tkinter + Matplotlib.

Files loaded (read-only, no retraining):
  - data/data_2425_nns.csv       raw dataset
  - models/noaa_lstm.keras       trained LSTM model
  - models/training_log.csv      epoch-level metrics from training
  - models/metrics.json          final evaluation metrics

Run:
    python results_viewer.py
"""

import os
import math
import json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")                          # embed in Tkinter
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf

# ── Paths (match train.py exactly) ────────────────────────────────────────────
DATA_PATH    = "data/data_2425_nns.csv"
MODEL_PATH   = "models/noaa_lstm.keras"
LOG_CSV      = "models/training_log.csv"
METRICS_JSON = "models/metrics.json"

SEQ_LEN      = 50     # must match train.py
SAMPLE_SIZE  = 1000   # default points shown in line/scatter plots

# ── Global prediction cache ───────────────────────────────────────────────────
# Filled once on first call to get_predictions(); reused thereafter.
_cache = {
    "y_true":        None,   # inverse-transformed actual values
    "y_pred":        None,   # inverse-transformed LSTM predictions
    "baseline_pred": None,   # naive (persistence) baseline predictions
    "ready":         False,
}


# =============================================================================
# DATA / PREDICTION HELPERS
# =============================================================================

def load_metrics():
    """Load models/metrics.json and return as a dict."""
    with open(METRICS_JSON, "r") as f:
        return json.load(f)


def load_training_log():
    """Load models/training_log.csv and return as a DataFrame."""
    df = pd.read_csv(LOG_CSV)
    df.columns = df.columns.str.strip()
    return df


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


def get_predictions():
    """
    Reproduce the exact preprocessing pipeline from train.py,
    run inference with the saved model, and cache results.

    Pipeline mirrors train.py steps 1-13 exactly:
      - timestamp parsing, cyclic time-feature engineering
      - motion features: delta_velocity, acceleration (2 NaN rows dropped)
      - 7-feature input: velocity + delta_velocity + acceleration
                         + hour_sin/cos + day_of_year_sin/cos
      - 80/20 chronological split BEFORE scaling
      - scaler_X fitted on all 7 training columns
      - sequences shape (N, 50, 7)

    Returns (y_true, y_pred, baseline_pred) -- all in real velocity units.
    """
    if _cache["ready"]:
        return _cache["y_true"], _cache["y_pred"], _cache["baseline_pred"]

    # ── 1. Load and clean the dataset ──────────────────────────────────────
    print("Loading dataset ...")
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

    # ── 2. Engineer cyclic time features (mirrors train.py Step 3) ──────────
    # hour_sin / hour_cos  encode the time-of-day cycle (period = 24 h)
    # day_of_year_sin/cos  encode the seasonal cycle    (period = 365.25 days)
    hour_frac = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * math.pi * hour_frac / 24.0)
    df["hour_cos"] = np.cos(2 * math.pi * hour_frac / 24.0)

    day_of_year = df["timestamp"].dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * math.pi * day_of_year / 365.25)
    df["day_of_year_cos"] = np.cos(2 * math.pi * day_of_year / 365.25)

    # ── 2b. Motion (slope) features (mirrors train.py Step 3b) ───────────────
    df["delta_velocity"] = df["velocity"].diff()          # 1 leading NaN
    df["acceleration"]   = df["delta_velocity"].diff()    # 1 more NaN (2 total)
    df = df.dropna(subset=["delta_velocity", "acceleration"]).reset_index(drop=True)

    # ── 3. Build target (next-step velocity) ────────────────────────────────
    df["target"] = df["velocity"].shift(-1)
    df = df.dropna(subset=["target"])

    # ── 4. Chronological 80/20 split ────────────────────────────────────────
    # Split BEFORE scaling to prevent data leakage (same order as train.py).
    features_raw = df[FEATURES].values          # shape (N, 7)
    targets_raw  = df["target"].values
    split_idx    = int(len(features_raw) * 0.80)

    train_features = features_raw[:split_idx]   # shape (0.8N, 7)
    test_features  = features_raw[split_idx:]   # shape (0.2N, 7)
    train_targets  = targets_raw[:split_idx]
    test_targets   = targets_raw[split_idx:]

    # ── 5. Scale on training data only (prevents leakage) ───────────────────
    # scaler_X sees all 7 columns, consistent with train.py.
    scaler_X = MinMaxScaler()
    train_features_scaled = scaler_X.fit_transform(train_features)
    test_features_scaled  = scaler_X.transform(test_features)

    scaler_y = MinMaxScaler()
    scaler_y.fit(train_targets.reshape(-1, 1))
    test_targets_scaled = scaler_y.transform(test_targets.reshape(-1, 1)).ravel()

    # ── 6. Build 50-step sequences for the test set ─────────────────────────
    # Each window has shape (SEQ_LEN, n_features) = (50, 7).
    X_test, y_test = [], []
    for i in range(len(test_features_scaled) - SEQ_LEN):
        X_test.append(test_features_scaled[i : i + SEQ_LEN])
        y_test.append(test_targets_scaled[i + SEQ_LEN])
    X_test = np.array(X_test, dtype=np.float32)   # shape (n_test, 50, 7)
    y_test = np.array(y_test, dtype=np.float32)

    # ── 7. Load model and predict ────────────────────────────────────────────
    print("Loading model and running inference ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Diagnostic prints required by task spec
    print(f"  Feature count      : {len(FEATURES)}")
    print(f"  Features           : {FEATURES}")
    print(f"  X_test shape       : {X_test.shape}")
    print(f"  model.input_shape  : {model.input_shape}")

    y_pred_scaled = model.predict(X_test, verbose=0).ravel()

    # ── 8. Inverse-transform back to real velocity units ────────────────────
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

    # ── 9. Naive baseline: last velocity in each window ─────────────────────
    # X_test[:, -1, 0] is the scaled velocity at the last step of every window
    # (index 0 = "velocity" in FEATURES).  scaler_X has 7 columns, so we must
    # build a full-width dummy array and inverse-transform only column 0.
    baseline_scaled = X_test[:, -1, 0]
    dummy = np.zeros((len(baseline_scaled), len(FEATURES)), dtype=np.float32)
    dummy[:, 0] = baseline_scaled
    baseline_pred = scaler_X.inverse_transform(dummy)[:, 0]

    # ── 10. Store in cache ───────────────────────────────────────────────────
    _cache["y_true"]        = y_true
    _cache["y_pred"]        = y_pred
    _cache["baseline_pred"] = baseline_pred
    _cache["ready"]         = True

    print(f"Predictions cached. Test samples: {len(y_true):,}")
    return y_true, y_pred, baseline_pred


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_actual_vs_predicted(ax, show_prediction=False, n=SAMPLE_SIZE):
    """
    Plot actual velocity (and optionally LSTM prediction) for the first n
    test samples. Predictions are only loaded if 'show_prediction' is True.
    """
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    if not show_prediction:
        # Show only actual values -- no model loading needed
        # We still need to build y_true from the raw data
        y_true, _, _ = get_predictions()
        sample = y_true[:n]
        ax.plot(sample, color="#74c7ec", linewidth=1.0, label="Actual Velocity")
        ax.set_title("Actual Velocity (first %d test samples)" % n,
                     color="white", fontsize=12, pad=10)
    else:
        y_true, y_pred, _ = get_predictions()
        sample_true = y_true[:n]
        sample_pred = y_pred[:n]
        ax.plot(sample_true, color="#74c7ec", linewidth=1.0,
                label="Actual Velocity", alpha=0.85)
        ax.plot(sample_pred, color="#f38ba8", linewidth=1.0,
                label="LSTM Predicted", alpha=0.85)
        ax.set_title("Actual vs Predicted Velocity (first %d test samples)" % n,
                     color="white", fontsize=12, pad=10)

    ax.set_xlabel("Sample Index", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("Velocity (cm/s)", color="#cdd6f4", fontsize=10)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


def plot_training_loss(ax):
    """Plot training loss vs validation loss per epoch."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    df = load_training_log()
    epochs = df["epoch"] + 1   # 0-indexed -> 1-indexed

    ax.plot(epochs, df["loss"],     color="#a6e3a1", linewidth=2,
            marker="o", markersize=4, label="Train Loss")
    ax.plot(epochs, df["val_loss"], color="#f38ba8", linewidth=2,
            marker="s", markersize=4, label="Val Loss", linestyle="--")

    ax.set_title("Training Loss by Epoch", color="white", fontsize=12, pad=10)
    ax.set_xlabel("Epoch", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("Loss (MSE)", color="#cdd6f4", fontsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


def plot_training_mae(ax):
    """Plot training MAE vs validation MAE per epoch."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    df = load_training_log()
    epochs = df["epoch"] + 1

    ax.plot(epochs, df["mae"],     color="#89b4fa", linewidth=2,
            marker="o", markersize=4, label="Train MAE")
    ax.plot(epochs, df["val_mae"], color="#fab387", linewidth=2,
            marker="s", markersize=4, label="Val MAE", linestyle="--")

    ax.set_title("Training MAE by Epoch", color="white", fontsize=12, pad=10)
    ax.set_xlabel("Epoch", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("MAE", color="#cdd6f4", fontsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


def plot_training_rmse(ax):
    """Plot training RMSE vs validation RMSE per epoch."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    df = load_training_log()
    epochs = df["epoch"] + 1

    ax.plot(epochs, df["rmse"],     color="#cba6f7", linewidth=2,
            marker="o", markersize=4, label="Train RMSE")
    ax.plot(epochs, df["val_rmse"], color="#f9e2af", linewidth=2,
            marker="s", markersize=4, label="Val RMSE", linestyle="--")

    ax.set_title("Training RMSE by Epoch", color="white", fontsize=12, pad=10)
    ax.set_xlabel("Epoch", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("RMSE", color="#cdd6f4", fontsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


def plot_lstm_vs_baseline(ax):
    """Bar chart: LSTM vs naive baseline for MAE and RMSE."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    m = load_metrics()
    metrics_names = ["MAE", "RMSE"]
    lstm_vals     = [m["lstm_mae"],     m["lstm_rmse"]]
    base_vals     = [m["baseline_mae"], m["baseline_rmse"]]

    x     = np.arange(len(metrics_names))
    width = 0.32

    bars_lstm = ax.bar(x - width / 2, lstm_vals, width,
                       label="LSTM", color="#89b4fa", edgecolor="#1e1e2e",
                       linewidth=0.8, zorder=3)
    bars_base = ax.bar(x + width / 2, base_vals, width,
                       label="Baseline (Persistence)", color="#f38ba8",
                       edgecolor="#1e1e2e", linewidth=0.8, zorder=3)

    # Value labels on top of each bar
    for bar in bars_lstm:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", color="#cdd6f4", fontsize=8)
    for bar in bars_base:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", color="#cdd6f4", fontsize=8)

    ax.set_title("LSTM vs Baseline Metrics", color="white", fontsize=12, pad=10)
    ax.set_ylabel("Error (cm/s)", color="#cdd6f4", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, color="#cdd6f4", fontsize=10)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, axis="y", color="#45475a", alpha=0.4, linewidth=0.5, zorder=0)


def plot_error_distribution(ax, n=SAMPLE_SIZE):
    """Histogram of (actual - predicted) residuals for first n samples."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    y_true, y_pred, _ = get_predictions()
    errors = (y_true - y_pred)[:n]

    ax.hist(errors, bins=50, color="#a6e3a1", edgecolor="#1e1e2e",
            linewidth=0.5, alpha=0.9)
    ax.axvline(0, color="#f38ba8", linewidth=1.5, linestyle="--",
               label="Zero Error")
    ax.axvline(errors.mean(), color="#f9e2af", linewidth=1.5, linestyle="-.",
               label=f"Mean Error ({errors.mean():.3f})")

    ax.set_title("Error Distribution (Actual - Predicted)",
                 color="white", fontsize=12, pad=10)
    ax.set_xlabel("Error (cm/s)", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("Count", color="#cdd6f4", fontsize=10)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


def plot_scatter(ax, n=SAMPLE_SIZE):
    """Scatter plot: actual vs predicted with y=x reference line."""
    ax.clear()
    ax.set_facecolor("#1e1e2e")

    y_true, y_pred, _ = get_predictions()
    sample_true = y_true[:n]
    sample_pred = y_pred[:n]

    ax.scatter(sample_true, sample_pred, alpha=0.5, s=20,
               color="white", edgecolors="none", label="Predictions")

    # y = x perfect-prediction line
    mn = min(sample_true.min(), sample_pred.min())
    mx = max(sample_true.max(), sample_pred.max())
    ax.plot([mn, mx], [mn, mx], color="#f38ba8", linewidth=1.5,
            linestyle="--", label="Perfect Prediction (y = x)")

    ax.set_title("Actual vs Predicted Scatter (%d samples)" % n,
                 color="white", fontsize=12, pad=10)
    ax.set_xlabel("Actual Velocity (cm/s)", color="#cdd6f4", fontsize=10)
    ax.set_ylabel("Predicted Velocity (cm/s)", color="#cdd6f4", fontsize=10)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#45475a")
    ax.legend(facecolor="#313244", labelcolor="#cdd6f4", fontsize=9,
              framealpha=0.8)
    ax.grid(True, color="#45475a", alpha=0.4, linewidth=0.5)


# =============================================================================
# TKINTER APPLICATION
# =============================================================================

# Map dropdown labels to internal keys
GRAPH_OPTIONS = [
    "Actual vs Predicted Velocity",
    "Training Loss by Epoch",
    "Training MAE by Epoch",
    "Training RMSE by Epoch",
    "LSTM vs Baseline Metrics",
    "Error Distribution",
    "Actual vs Predicted Scatter",
]

# Graphs that require running model inference
NEEDS_PREDICTIONS = {
    "Actual vs Predicted Velocity",
    "Error Distribution",
    "Actual vs Predicted Scatter",
}


class ResultsViewer:
    """Main application window."""

    def __init__(self, root):
        self.root = root
        self.root.title("AquaRoute AI - Results Viewer")
        self.root.configure(bg="#1e1e2e")
        self.root.minsize(900, 620)

        # Track whether prediction overlay is active
        self._prediction_shown = False

        # Build the UI layout
        self._build_header()
        self._build_summary()
        self._build_canvas_area()

    # ── UI builders ──────────────────────────────────────────────────────────

    def _build_header(self):
        """Top bar: dropdown + buttons."""
        header = tk.Frame(self.root, bg="#181825", pady=8, padx=12)
        header.pack(side=tk.TOP, fill=tk.X)

        # Title label
        tk.Label(
            header,
            text="AquaRoute AI - Results Viewer",
            bg="#181825", fg="#cba6f7",
            font=("Segoe UI", 14, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 20))

        # Dropdown (Combobox)
        self.graph_var = tk.StringVar(value=GRAPH_OPTIONS[0])
        combo = ttk.Combobox(
            header,
            textvariable=self.graph_var,
            values=GRAPH_OPTIONS,
            state="readonly",
            width=34,
            font=("Segoe UI", 10),
        )
        combo.pack(side=tk.LEFT, padx=(0, 10))
        combo.bind("<<ComboboxSelected>>", self._on_graph_changed)

        # Style the combobox (dark background)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                        fieldbackground="#313244",
                        background="#313244",
                        foreground="#cdd6f4",
                        selectbackground="#45475a",
                        selectforeground="#cdd6f4",
                        arrowcolor="#cba6f7")

        # "Show Graph" button
        self.btn_show = tk.Button(
            header,
            text="Show Graph",
            command=self._show_graph,
            bg="#89b4fa", fg="#1e1e2e",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=12, pady=4,
            cursor="hand2",
            activebackground="#74c7ec",
        )
        self.btn_show.pack(side=tk.LEFT, padx=(0, 8))

        # "Add AI Prediction" button (only enabled for the line graph)
        self.btn_add_pred = tk.Button(
            header,
            text="Add AI Prediction",
            command=self._add_prediction,
            bg="#a6e3a1", fg="#1e1e2e",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=12, pady=4,
            cursor="hand2",
            activebackground="#94e2d5",
            state=tk.NORMAL,   # will be toggled by _on_graph_changed
        )
        self.btn_add_pred.pack(side=tk.LEFT, padx=(0, 8))
        self._update_add_pred_button()

        # "Export PNG" button
        self.btn_export = tk.Button(
            header,
            text="Export PNG",
            command=self._export_png,
            bg="#f9e2af", fg="#1e1e2e",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT, padx=12, pady=4,
            cursor="hand2",
            activebackground="#fab387",
        )
        self.btn_export.pack(side=tk.LEFT)

    def _build_summary(self):
        """Small text summary bar below the header."""
        frame = tk.Frame(self.root, bg="#181825", pady=5, padx=12)
        frame.pack(side=tk.TOP, fill=tk.X)

        try:
            m = load_metrics()
            beat = "YES" if m.get("lstm_beats_baseline") else "NO"
            summary = (
                f"Dataset: {m.get('row_count', '?'):,} rows  |  "
                f"LSTM MAE: {m.get('lstm_mae', '?'):.4f}  "
                f"RMSE: {m.get('lstm_rmse', '?'):.4f}  |  "
                f"Baseline MAE: {m.get('baseline_mae', '?'):.4f}  "
                f"RMSE: {m.get('baseline_rmse', '?'):.4f}  |  "
                f"LSTM beats baseline: {beat}"
            )
        except Exception as exc:
            summary = f"Could not load metrics.json: {exc}"

        tk.Label(
            frame,
            text=summary,
            bg="#181825", fg="#a6adc8",
            font=("Segoe UI", 9),
            anchor=tk.W,
        ).pack(fill=tk.X)

    def _build_canvas_area(self):
        """Matplotlib figure embedded in a Tkinter frame."""
        canvas_frame = tk.Frame(self.root, bg="#1e1e2e")
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Create the figure with dark background
        self.fig, self.ax = plt.subplots(figsize=(9, 5))
        self.fig.patch.set_facecolor("#1e1e2e")
        self.ax.set_facecolor("#1e1e2e")

        # Embed in Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Matplotlib navigation toolbar (zoom, pan, etc.)
        toolbar_frame = tk.Frame(canvas_frame, bg="#181825")
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        toolbar.configure(background="#181825")
        for btn in toolbar.winfo_children():
            try:
                btn["background"] = "#181825"
            except Exception:
                pass
            try:
                btn["foreground"] = "#cdd6f4"
            except Exception:
                pass
        toolbar.update()

        # Draw a welcome placeholder
        self._draw_placeholder()

    def _draw_placeholder(self):
        """Show a welcome message on the empty canvas."""
        self.ax.clear()
        self.ax.set_facecolor("#1e1e2e")
        self.ax.text(
            0.5, 0.5,
            "Select a graph type and click \"Show Graph\"",
            transform=self.ax.transAxes,
            ha="center", va="center",
            fontsize=13, color="#6c7086",
            fontstyle="italic",
        )
        self.ax.axis("off")
        self.canvas.draw()

    # ── Event handlers ───────────────────────────────────────────────────────

    def _on_graph_changed(self, event=None):
        """Called when the user picks a different graph from the dropdown."""
        self._prediction_shown = False
        self._update_add_pred_button()

    def _update_add_pred_button(self):
        """
        Enable 'Add AI Prediction' only for the Actual vs Predicted line graph.
        """
        selected = self.graph_var.get()
        if selected == "Actual vs Predicted Velocity":
            self.btn_add_pred.config(state=tk.NORMAL, bg="#a6e3a1")
        else:
            self.btn_add_pred.config(state=tk.DISABLED, bg="#45475a")

    def _show_graph(self):
        """Render the currently selected graph."""
        selected = self.graph_var.get()
        self._prediction_shown = False
        self._update_add_pred_button()

        try:
            self._render(selected, show_prediction=False)
        except Exception as exc:
            messagebox.showerror(
                "Error",
                f"Failed to draw graph:\n{exc}",
            )

    def _add_prediction(self):
        """
        Overlay the LSTM prediction on the Actual vs Predicted line graph.
        Only works when that graph is already displayed.
        """
        selected = self.graph_var.get()
        if selected != "Actual vs Predicted Velocity":
            return

        self._prediction_shown = True
        try:
            self._render(selected, show_prediction=True)
        except Exception as exc:
            messagebox.showerror(
                "Error",
                f"Failed to load predictions:\n{exc}",
            )

    def _render(self, graph_name, show_prediction=False):
        """Dispatch to the appropriate plotting function."""
        # Show a "loading" message for graphs that run inference
        if graph_name in NEEDS_PREDICTIONS and not _cache["ready"]:
            self.ax.clear()
            self.ax.set_facecolor("#1e1e2e")
            self.ax.text(
                0.5, 0.5,
                "Running inference on test set, please wait ...",
                transform=self.ax.transAxes,
                ha="center", va="center",
                fontsize=12, color="#f9e2af",
            )
            self.ax.axis("off")
            self.canvas.draw()
            self.root.update()        # refresh UI before blocking call

        if graph_name == "Actual vs Predicted Velocity":
            plot_actual_vs_predicted(self.ax,
                                     show_prediction=show_prediction)
        elif graph_name == "Training Loss by Epoch":
            plot_training_loss(self.ax)
        elif graph_name == "Training MAE by Epoch":
            plot_training_mae(self.ax)
        elif graph_name == "Training RMSE by Epoch":
            plot_training_rmse(self.ax)
        elif graph_name == "LSTM vs Baseline Metrics":
            plot_lstm_vs_baseline(self.ax)
        elif graph_name == "Error Distribution":
            plot_error_distribution(self.ax)
        elif graph_name == "Actual vs Predicted Scatter":
            plot_scatter(self.ax)

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

    def _export_png(self):
        """Save the current figure as a PNG file."""
        selected = self.graph_var.get()
        default_name = selected.replace(" ", "_") + ".png"

        filepath = filedialog.asksaveasfilename(
            title="Export graph as PNG",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")],
        )
        if not filepath:
            return   # user cancelled

        self.fig.savefig(filepath, dpi=150, bbox_inches="tight",
                         facecolor=self.fig.get_facecolor())
        messagebox.showinfo("Exported", f"Graph saved to:\n{filepath}")
        print(f"Graph exported -> {filepath}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    # Print startup summary to console
    print("=" * 55)
    print("  AquaRoute AI - Results Viewer")
    print("=" * 55)
    try:
        m = load_metrics()
        beat = "YES" if m.get("lstm_beats_baseline") else "NO"
        print(f"  Dataset rows        : {m.get('row_count', '?'):,}")
        print(f"  LSTM MAE            : {m.get('lstm_mae', '?'):.6f}")
        print(f"  LSTM RMSE           : {m.get('lstm_rmse', '?'):.6f}")
        print(f"  Baseline MAE        : {m.get('baseline_mae', '?'):.6f}")
        print(f"  Baseline RMSE       : {m.get('baseline_rmse', '?'):.6f}")
        print(f"  LSTM beats baseline : {beat}")
    except Exception as exc:
        print(f"  Could not load metrics.json: {exc}")
    print("=" * 55)
    print()

    # Launch Tkinter window
    root = tk.Tk()
    app = ResultsViewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
