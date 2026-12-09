# EV Flow — Physics-Informed ML Range Predictor & Smart Charging Platform

An advanced Electric Vehicle (EV) range estimation, multi-stop route planning, and ML-powered charging station pre-booking platform built with Flask, scikit-learn, and SQLite.

## Run Locally
1. Install dependencies (Python 3.9+):
   ```bash
   pip install -r requirements.txt
   python3 app.py
   ```
   (On Windows: `run.bat`, on macOS/Linux: `./run.sh`.)
2. Open **http://127.0.0.1:5000** in your browser.

Trained models live in `model/` (`range_model.joblib`, `demand_model.joblib`, `metrics.json`). To retrain from scratch:
```bash
python3 train_model.py
```

## Core Architecture & Advanced Technology
| Layer | Implementation |
|---|---|
| **Physics Engine** (`ev_core.py`) | Longitudinal vehicle dynamics (aerodynamic drag with temperature-adjusted air density $\rho(T)$, rolling resistance with wet road & tire PSI offset, gravitational elevation grade, stop-and-go losses with SOC/temp-capped regenerative braking, heat-pump vs. PTC HVAC COP, and LFP/NMC thermal resistance) across 8 EVs. |
| **Range ML Ensemble** (`train_model.py`) | 15,000-row telemetry dataset with 31 physics-aware features benchmarking **Ridge Regression**, **Random Forest**, **Extra Trees**, **Neural Network (MLP)**, **HistGradientBoosting**, and a **Stacking Ensemble** (`R² = 0.9858`, 5-fold CV `0.9801 ± 0.0009`). |
| **Uncertainty Quantification** | **Conformal Quantile Regression (CQR)** over `HistGradientBoostingRegressor(loss="quantile")` producing calibrated **P10 / P50 / P90** confidence bands (`80.9%` empirical coverage). |
| **Station Demand ML** (`demand_model.joblib`) | Dedicated `HistGradientBoostingRegressor` (`R² = 0.8673`, `MAE = 5.7%`) forecasting 12-hour charger occupancy & queue wait times by time-of-day, weekend, area traffic, power tier, temperature, and rain. |
| **Non-Linear CC-CV Charging** | Stepwise integration of CC-CV fast-charging taper curves with cold-gate thermal derating. |
| **Multi-Stop Route Planner** (`app.py`) | Dijkstra shortest-time routing over the 16-station charging network when a destination exceeds single-charge range. |
| **Explainable AI & Eco-Coach** | Physics energy decomposition (`Wh/km`), counterfactual feature attributions, speed-vs-range optimization curve, and 1-click Eco-Coach tips. |
| **Online Driver Calibration** | SQLite `trip_logs` + EWMA multiplier personalizing predictions from real observed `Wh/km`. |
| **Digital QR Passes & Batch CSV** | Dynamic SVG QR passes (`/api/qr/<code>`), CSV export, interactive Leaflet isochrone map, and `/api/batch-predict` CSV inference lab. |
