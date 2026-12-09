"""
train_model.py - Trains a multi-model EV consumption ensemble, quantile uncertainty
bounds (P10/P90), and an ML charging-station demand forecaster.

Run:  python3 train_model.py
Outputs:
  data/ev_range_dataset.csv
  model/range_model.joblib       (best model + quantile P10/P90 models)
  model/demand_model.joblib      (station occupancy ML forecaster)
  model/metrics.json             (benchmarks, CV, importances, residuals, scatter)
"""
import json
import os
import time
import warnings
import joblib
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ev_core import (
    DEMAND_FEATURES,
    FEATURES,
    build_demand_features,
    build_features,
    generate_dataset,
    generate_demand_dataset,
)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "data", "ev_range_dataset.csv")
MODEL_PKL = os.path.join(BASE, "model", "range_model.joblib")
DEMAND_PKL = os.path.join(BASE, "model", "demand_model.joblib")
METRICS_JSON = os.path.join(BASE, "model", "metrics.json")


def evaluate_range_predictions(test_df, y_true_wh, pred_wh):
    pred_wh = np.maximum(pred_wh, 60.0)
    pred_range = (
        test_df["soc"].values / 100.0
        * test_df["usable_kwh"].values
        * test_df["soh"].values
        * 1000.0
        / pred_wh
    )
    actual_range = test_df["range_km"].values
    return {
        "r2": round(float(r2_score(y_true_wh, pred_wh)), 4),
        "mae_wh_km": round(float(mean_absolute_error(y_true_wh, pred_wh)), 2),
        "rmse_wh_km": round(float(np.sqrt(mean_squared_error(y_true_wh, pred_wh))), 2),
        "range_mae_km": round(float(mean_absolute_error(actual_range, pred_range)), 2),
        "range_mape_pct": round(
            float(np.mean(np.abs(actual_range - pred_range) / np.maximum(actual_range, 1.0)) * 100),
            2,
        ),
    }, pred_range


def train(verbose=True):
    t0 = time.time()
    os.makedirs(os.path.join(BASE, "data"), exist_ok=True)
    os.makedirs(os.path.join(BASE, "model"), exist_ok=True)

    # ---- 1. Range & Energy Consumption Ensemble ----------------------------
    df = generate_dataset(15000, seed=42)
    df.to_csv(DATA_CSV, index=False)
    X, y = build_features(df), df["consumption_wh_km"]

    idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=42)
    Xtr, Xte = X.loc[idx_train], X.loc[idx_test]
    ytr, yte = y.loc[idx_train], y.loc[idx_test]
    test_df = df.loc[idx_test]

    hgb = HistGradientBoostingRegressor(
        max_iter=350, max_depth=6, learning_rate=0.06, min_samples_leaf=14, random_state=42
    )
    et = ExtraTreesRegressor(
        n_estimators=70, max_depth=13, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    rf = RandomForestRegressor(
        n_estimators=70, max_depth=13, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            alpha=0.05,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=42,
        ),
    )

    candidates = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
        "Random Forest": rf,
        "Extra Trees": et,
        "Neural Network (MLP)": mlp,
        "HistGradientBoosting": hgb,
    }

    results = []
    best_name, best_model, best_r2, best_pred_range = None, None, -99.0, None

    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        metrics_row, pred_range = evaluate_range_predictions(test_df, yte, pred)
        metrics_row["model"] = name
        results.append(metrics_row)
        if verbose:
            print(f"{name:22s} R2={metrics_row['r2']:.4f}  Range MAE={metrics_row['range_mae_km']} km")
        if metrics_row["r2"] > best_r2:
            best_name, best_model, best_r2, best_pred_range = name, model, metrics_row["r2"], pred_range

    # Stacking Ensemble combining tree, random forest, histogram GBDT, and MLP
    stack = StackingRegressor(
        estimators=[
            ("hgb", HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.06, min_samples_leaf=14, random_state=42)),
            ("et", ExtraTreesRegressor(n_estimators=55, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1)),
            ("rf", RandomForestRegressor(n_estimators=55, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1)),
            ("mlp", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(96, 48), alpha=0.05, max_iter=250, early_stopping=True, random_state=42))),
        ],
        final_estimator=RidgeCV(),
        cv=3,
        n_jobs=-1,
    )
    stack.fit(Xtr, ytr)
    stack_pred = stack.predict(Xte)
    stack_row, stack_range = evaluate_range_predictions(test_df, yte, stack_pred)
    stack_row["model"] = "Stacking Ensemble"
    results.append(stack_row)
    if verbose:
        print(f"{'Stacking Ensemble':22s} R2={stack_row['r2']:.4f}  Range MAE={stack_row['range_mae_km']} km")

    if stack_row["r2"] >= best_r2 - 0.0005:
        best_name = "Stacking Ensemble"
        best_model = stack
        best_r2 = stack_row["r2"]
        best_pred_range = stack_range

    # Quantile Uncertainty Models + Conformal Quantile Regression (CQR) calibration
    Xtr_q, Xcal, ytr_q, ycal = train_test_split(Xtr, ytr, test_size=0.15, random_state=42)
    q10_wh = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, max_iter=280, max_depth=6, learning_rate=0.06, random_state=42
    ).fit(Xtr_q, ytr_q)
    q90_wh = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, max_iter=280, max_depth=6, learning_rate=0.06, random_state=42
    ).fit(Xtr_q, ytr_q)

    cal_low = q10_wh.predict(Xcal)
    cal_high = q90_wh.predict(Xcal)
    cqr_scores = np.maximum(cal_low - ycal.values, ycal.values - cal_high)
    cqr_pad = float(np.quantile(cqr_scores, 0.82))

    pred_q10_wh = np.maximum(q10_wh.predict(Xte) - cqr_pad, 60.0)
    pred_q90_wh = np.maximum(q90_wh.predict(Xte) + cqr_pad, 60.0)
    # Note: lower Wh/km = P90 optimistic range; higher Wh/km = P10 conservative range
    range_p90 = test_df["soc"].values / 100.0 * test_df["usable_kwh"].values * test_df["soh"].values * 1000.0 / pred_q10_wh
    range_p10 = test_df["soc"].values / 100.0 * test_df["usable_kwh"].values * test_df["soh"].values * 1000.0 / pred_q90_wh
    coverage = float(np.mean((test_df["range_km"].values >= range_p10) & (test_df["range_km"].values <= range_p90)) * 100)

    # 5-fold cross-validation on fast HGB core for rigorous validation
    cv_scores = cross_val_score(
        HistGradientBoostingRegressor(max_iter=250, max_depth=6, learning_rate=0.06, random_state=42),
        X, y, cv=5, scoring="r2", n_jobs=-1,
    )

    # Static rated dashboard baseline
    static_range = (
        test_df["soc"].values / 100.0
        * test_df["usable_kwh"].values
        * test_df["soh"].values
        * 1000.0
        / test_df["base_wh_km"].values
    )
    baseline = {
        "range_mae_km": round(float(mean_absolute_error(test_df["range_km"], static_range)), 2),
        "range_mape_pct": round(
            float(np.mean(np.abs(test_df["range_km"] - static_range) / test_df["range_km"]) * 100), 2
        ),
    }

    # Permutation importance on 1,000 test rows (model-agnostic XAI)
    perm = permutation_importance(best_model, Xte.iloc[:1000], yte.iloc[:1000], n_repeats=4, random_state=42, n_jobs=-1)
    imp_raw = np.maximum(perm.importances_mean, 0.0)
    imp_norm = imp_raw / np.maximum(imp_raw.sum(), 1e-9)
    importances = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(FEATURES, imp_norm)],
        key=lambda d: -d["importance"],
    )

    # Scatter + Uncertainty Band (250 points) & Residual Histogram
    rng_s = np.random.default_rng(0)
    sample_idx = rng_s.choice(len(test_df), 250, replace=False)
    scatter = [
        [
            round(float(test_df["range_km"].iloc[i]), 1),
            round(float(best_pred_range[i]), 1),
            round(float(range_p10[i]), 1),
            round(float(range_p90[i]), 1),
        ]
        for i in sample_idx
    ]
    residuals = test_df["range_km"].values - best_pred_range
    hist_counts, hist_edges = np.histogram(np.clip(residuals, -30, 30), bins=15)
    residual_hist = [
        {"bin": f"{hist_edges[i]:.0f}..{hist_edges[i+1]:.0f}", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    bundle = {
        "point": best_model,
        "q10_wh": q10_wh,
        "q90_wh": q90_wh,
        "cqr_pad": cqr_pad,
        "name": best_name,
        "features": FEATURES,
    }
    joblib.dump(bundle, MODEL_PKL, compress=3)

    # ---- 2. ML Station Demand & Wait-Time Forecaster -----------------------
    ddf = generate_demand_dataset(8000, seed=101)
    Xd, yd = build_demand_features(ddf), ddf["occupancy_rate"]
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, random_state=42)
    demand_model = HistGradientBoostingRegressor(
        max_iter=220, max_depth=5, learning_rate=0.06, random_state=42
    ).fit(Xd_tr, yd_tr)
    d_pred = np.clip(demand_model.predict(Xd_te), 0.0, 1.0)
    demand_metrics = {
        "model": "HistGradientBoosting Forecaster",
        "rows": int(len(ddf)),
        "r2": round(float(r2_score(yd_te, d_pred)), 4),
        "mae_pct": round(float(mean_absolute_error(yd_te, d_pred) * 100), 2),
        "features": DEMAND_FEATURES,
    }
    joblib.dump(demand_model, DEMAND_PKL, compress=3)

    metrics = {
        "best_model": best_name,
        "models": sorted(results, key=lambda x: -x["r2"]),
        "baseline_static": baseline,
        "cv_r2_mean": round(float(np.mean(cv_scores)), 4),
        "cv_r2_std": round(float(np.std(cv_scores)), 4),
        "quantile_coverage_pct": round(coverage, 1),
        "dataset": {
            "rows": int(len(df)),
            "train": int(len(idx_train)),
            "test": int(len(idx_test)),
            "features": FEATURES,
        },
        "importances": importances[:12],
        "scatter": scatter,
        "residual_hist": residual_hist,
        "demand_model": demand_metrics,
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f)

    if verbose:
        print(f"\nWinner: {best_name} | CV R2={metrics['cv_r2_mean']}±{metrics['cv_r2_std']} | P10-P90 Coverage={coverage:.1f}%")
        print(f"Demand Forecaster: R2={demand_metrics['r2']} | MAE={demand_metrics['mae_pct']}%")
        print(f"Saved models in {metrics['train_seconds']}s -> {MODEL_PKL}, {DEMAND_PKL}")
    return metrics


if __name__ == "__main__":
    train()
