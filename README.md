# Seismic Forward Modeling Engine

## Project Overview
This project is a Python-based simulation of a **2D Seismic Survey**. It demonstrates the fundamental physics of reflection seismology used in oil & gas exploration.

## Features
1.  **Geological Modeling:** Generates a 2D velocity model with stratigraphy and salt bodies.
2.  **Ricker Wavelet Simulation:** Creates a 20Hz seismic source wavelet.
3.  **Forward Modeling:** Uses convolution to generate a synthetic seismogram from the reflectivity series.

## Tech Stack
* **Python:** Core Logic
* **NumPy:** Vectorized calculations & Signal Processing
* **Matplotlib:** Scientific Visualization

## How to Run
```bash
python velocity_model.py