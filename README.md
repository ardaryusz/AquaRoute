<div align="center"> 
<img src="aquaroute.png" width="430" height="250">
</div>
<div align="center">
<h1> AquaRoute </h1>
</div>
<div align="center">
<h3>AI-powered tidal current forecasting using LSTM neural networks and
NOAA data.</h3>
</div>

## Overview

AquaRoute is a machine learning project developed during the **Lead Up
Program at Istanbul Technical University (ITU)**. It predicts tidal
current velocities using historical NOAA data and Long Short-Term Memory
(LSTM) neural networks.

### Features

- High-accuracy one-step LSTM model
- Dedicated live 10-step forecasting model
- Historical replay mode
- Live NOAA synchronization
- Interactive visualization
- MAE and RMSE evaluation

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Tkinter

## Project Structure

```text
train.py
livetrain.py
livedemo.py
results_viewer.py
models/
data/
```

## Dataset

- Source: NOAA (National Oceanic and Atmospheric Administration)
- Training: Historical 2024--2025 data
- Live Demo: Unseen 2026 NOAA data

## Results

The final one-step model achieved an average prediction error of
approximately **0.13 cm/s MAE** while outperforming a persistence
baseline.

## Authors

**Lead Programmer:** Arda

**Prototype Developer:** Efe

**Researcher:** Azra

**Presentation & Documentation:** Ceylin

**Presentation & Documentation:** Derin

Developed during the Lead Up Program at Istanbul Technical University.
