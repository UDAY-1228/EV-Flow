"""
app.py - EV Flow: Advanced ML EV Range Predictor, Multi-Stop Route Planner &
Intelligent Charging Station Pre-booking Server.

Run:  python3 app.py  ->  http://127.0.0.1:5000
"""
import heapq
import io
import json
import os
import secrets
import sqlite3
import urllib.request
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

import ev_core as core
from train_model import DEMAND_PKL, METRICS_JSON, MODEL_PKL, train

BASE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = "/tmp" if os.environ.get("VERCEL") else BASE
DB_PATH = os.path.join(DB_DIR, "bookings.db")

app = Flask(__name__, static_folder="static", static_url_path="/static")

# ---- Load (or auto-train) ML models & metadata -----------------------------
if not (os.path.exists(MODEL_PKL) and os.path.exists(DEMAND_PKL) and os.path.exists(METRICS_JSON)):
    print("Trained models missing - running training pipeline...")
    train()

MODEL_BUNDLE = joblib.load(MODEL_PKL)
DEMAND_MODEL = joblib.load(DEMAND_PKL)
with open(METRICS_JSON, encoding="utf-8") as _f:
    METRICS = json.load(_f)
with open(os.path.join(BASE, "data", "stations.json"), encoding="utf-8") as _f:
    STATIONS = json.load(_f)
STATION_BY_ID = {s["id"]: s for s in STATIONS}

PRESET_LOCATIONS = {
    "Gachibowli": [17.4250, 78.3300],
    "Kukatpally": [17.4800, 78.4200],
    "Secunderabad": [17.4600, 78.5200],
    "LB Nagar": [17.3300, 78.5800],
    "Banjara Hills": [17.4050, 78.4200],
    "Shamshabad (Airport)": [17.2700, 78.4000],
    "HITEC City": [17.4450, 78.3720],
    "Uppal": [17.4020, 78.5550],
}

DESTINATION_PRESETS = {
    "None (Local Radius)": None,
    "Shamshabad Airport (RGIA)": [17.2403, 78.4294],
    "Warangal Highway Gate (Bhongir)": [17.5105, 78.8880],
    "Srisailam Highway (Maheshwaram)": [17.1330, 78.4310],
    "Mumbai Highway (Sangareddy)": [17.6194, 78.0818],
    "Vijayawada Hwy (Choutuppal)": [17.2512, 78.8980],
    "Nizamabad Hwy (Medchal)": [17.6290, 78.4810],
}


# ---- SQLite Persistence ----------------------------------------------------
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS bookings(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT UNIQUE,
                station_id TEXT,
                slot_start TEXT,
                driver TEXT,
                vehicle TEXT,
                plate TEXT,
                arrival_soc REAL,
                target_soc REAL,
                kwh REAL,
                minutes INTEGER,
                cost INTEGER,
                status TEXT DEFAULT 'CONFIRMED',
                created_at TEXT
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS trip_logs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle TEXT,
                predicted_wh_km REAL,
                actual_wh_km REAL,
                distance_km REAL,
                temp_c REAL,
                style TEXT,
                ratio REAL,
                created_at TEXT
            )
        """)


init_db()


# ---- Online Driver Calibration ---------------------------------------------
def get_driver_calibration(vehicle_key=None):
    """Returns EWMA calibration multiplier (actual / predicted Wh/km) and log count."""
    with db() as con:
        if vehicle_key:
            rows = con.execute(
                "SELECT ratio FROM trip_logs WHERE vehicle=? ORDER BY id DESC LIMIT 12",
                (vehicle_key,),
            ).fetchall()
        else:
            rows = []
        if not rows:
            rows = con.execute(
                "SELECT ratio FROM trip_logs ORDER BY id DESC LIMIT 12"
            ).fetchall()
    if not rows:
        return 1.0, 0
    ratios = [float(r["ratio"]) for r in rows][::-1]  # oldest -> newest
    ewma = ratios[0]
    for r in ratios[1:]:
        ewma = 0.65 * ewma + 0.35 * r
    return float(np.clip(ewma, 0.84, 1.20)), len(rows)


# ---- Core ML Prediction + Quantile Uncertainty + Physics -------------------
def _bundle_predict(X):
    point_m = MODEL_BUNDLE["point"]
    q10_m = MODEL_BUNDLE["q10_wh"]
    q90_m = MODEL_BUNDLE["q90_wh"]
    pad = float(MODEL_BUNDLE.get("cqr_pad", 0.0))

    wh_p50 = np.maximum(point_m.predict(X), 60.0)
    wh_low = np.maximum(np.minimum(q10_m.predict(X) - pad, wh_p50 * 0.96), 55.0)
    wh_high = np.maximum(np.maximum(q90_m.predict(X) + pad, wh_p50 * 1.04), 65.0)
    return wh_p50, wh_low, wh_high


def predict_range_full(p, apply_calibration=True):
    """Returns comprehensive ML prediction, P10/P90 bounds, and physics breakdown."""
    row = core.params_to_row(p)
    X = core.build_features(row)
    wh_p50_arr, wh_low_arr, wh_high_arr = _bundle_predict(X)

    cal_factor, cal_count = (
        get_driver_calibration(row.iloc[0]["vehicle"]) if apply_calibration else (1.0, 0)
    )
    wh_p50 = float(wh_p50_arr[0]) * cal_factor
    wh_low = float(wh_low_arr[0]) * cal_factor
    wh_high = float(wh_high_arr[0]) * cal_factor

    r = row.iloc[0]
    avail_wh = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0)
    range_p50 = avail_wh / wh_p50
    range_p90 = avail_wh / wh_low     # optimistic (lower Wh/km)
    range_p10 = avail_wh / wh_high    # conservative (higher Wh/km)

    v = core.VEHICLES[r["vehicle"]]
    phys = core.physics_consumption_breakdown(
        r["soc"], r["soh"], r["capacity_kwh"], r["base_wh_km"],
        v["mass_kg"], v["cd_a"], v["crr"], v["drivetrain_eff"], v["regen_eff"],
        v["heat_pump"], v["is_lfp"], r["avg_speed"], r["traffic"],
        r["temp_c"], r["rain"], r["wind_kmh"], r["grade_pct"], r["load_kg"],
        r["tire_psi_delta"], r["regen_level"], r["ac_on"], r["aux_kw"],
        r["road"], r["style"],
    )
    breakdown = {
        "aero_wh_km": round(float(phys["aero_wh_km"]), 1),
        "rolling_wh_km": round(float(phys["rolling_wh_km"]), 1),
        "grade_wh_km": round(float(phys["grade_wh_km"]), 1),
        "traffic_net_wh_km": round(float(phys["traffic_net_wh_km"]), 1),
        "hvac_aux_wh_km": round(float(phys["hvac_aux_wh_km"]), 1),
        "thermal_loss_wh_km": round(float(phys["thermal_loss_wh_km"]), 1),
        "regen_recovered_wh_km": round(float(phys["regen_recovered_wh_km"]), 1),
    }

    return {
        "wh_km": wh_p50,
        "wh_low": wh_low,
        "wh_high": wh_high,
        "range_km": range_p50,
        "range_p10": range_p10,
        "range_p90": range_p90,
        "calibration_factor": round(cal_factor, 3),
        "calibration_trips": cal_count,
        "physics_breakdown": breakdown,
        "row": r,
    }


def factor_impacts(p, current_range):
    """Counterfactual XAI: km lost/gained by each condition vs ideal baseline."""
    baselines = [
        ("Traffic", {"traffic": 0}),
        ("Temperature", {"temp": 23}),
        ("AC / Heater", {"ac": False}),
        ("Elevation Grade", {"grade_pct": 0}),
        ("Wind", {"wind_kmh": 0}),
        ("Driving Style", {"style": "eco"}),
        ("Payload", {"load": 0}),
        ("Tire Pressure", {"tire_psi_delta": 0}),
        ("Rain / Wet Road", {"rain": False}),
        ("Regen Braking", {"regen_level": 3}),
    ]
    rows = []
    for _, override in baselines:
        q = dict(p)
        q.update(override)
        rows.append(core.params_to_row(q).iloc[0])
    batch_df = pd.DataFrame(rows)
    X_batch = core.build_features(batch_df)
    wh_batch, _, _ = _bundle_predict(X_batch)
    cal_factor, _ = get_driver_calibration(rows[0]["vehicle"])

    out = []
    for idx, (label, _) in enumerate(baselines):
        r = batch_df.iloc[idx]
        wh = float(wh_batch[idx]) * cal_factor
        r2 = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0 / wh)
        delta = round(r2 - current_range, 1)
        # Positive km_lost means current condition costs range vs ideal
        out.append({"factor": label, "km": round(max(0.0, delta), 1), "net_km": delta})
    return sorted(out, key=lambda d: d["km"], reverse=True)


def eco_recommendations(p, current_range):
    """Computes actionable AI Eco-Coach optimizations using the ML ensemble."""
    candidates = []
    speed = float(p.get("speed", 50))
    if speed > 65:
        q = dict(p, speed=min(65, speed - 15))
        candidates.append(("Reduce speed to " + str(int(q["speed"])) + " km/h", q))
    if p.get("style", "normal") != "eco":
        candidates.append(("Switch driving style to Eco", dict(p, style="eco")))
    if int(p.get("regen_level", 2)) < 3:
        candidates.append(("Set regenerative braking to Max (Level 3)", dict(p, regen_level=3)))
    if float(p.get("tire_psi_delta", 0)) < -1.5:
        candidates.append(("Inflate tires to recommended PSI", dict(p, tire_psi_delta=0)))
    if bool(p.get("ac", True)) and 18 <= float(p.get("temp", 30)) <= 27:
        candidates.append(("Turn off HVAC (ambient temp is mild)", dict(p, ac=False)))
    if speed > 65 and p.get("style", "normal") != "eco":
        candidates.append(("Combined Eco mode + 60 km/h cruise", dict(p, speed=60, style="eco", regen_level=3)))

    if not candidates:
        return [{"action": "Already running near peak efficiency!", "gain_km": 0.0}]

    rows = [core.params_to_row(q).iloc[0] for _, q in candidates]
    batch_df = pd.DataFrame(rows)
    wh_batch, _, _ = _bundle_predict(core.build_features(batch_df))
    cal_factor, _ = get_driver_calibration(rows[0]["vehicle"])

    tips = []
    for idx, (label, _) in enumerate(candidates):
        r = batch_df.iloc[idx]
        wh = float(wh_batch[idx]) * cal_factor
        new_range = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0 / wh)
        gain = round(new_range - current_range, 1)
        if gain > 0.8:
            tips.append({"action": label, "gain_km": gain})
    tips.sort(key=lambda x: -x["gain_km"])
    return tips[:4] if tips else [{"action": "Conditions are already well optimized.", "gain_km": 0.0}]


def speed_efficiency_curve(p):
    """Vectorized ML sweep from 25 to 115 km/h to visualize optimal speed."""
    speeds = [25, 35, 45, 55, 65, 75, 85, 95, 105, 115]
    rows = [core.params_to_row({**p, "speed": sp}).iloc[0] for sp in speeds]
    df_sp = pd.DataFrame(rows)
    wh_arr, _, _ = _bundle_predict(core.build_features(df_sp))
    cal_factor, _ = get_driver_calibration(rows[0]["vehicle"])

    curve = []
    for i, sp in enumerate(speeds):
        r = df_sp.iloc[i]
        wh = float(wh_arr[i]) * cal_factor
        km = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0 / wh)
        curve.append({"speed": sp, "wh_km": round(wh, 1), "range_km": round(km, 1)})
    return curve


# ---- ML Station Demand Forecaster & Slot Availability ----------------------
def predict_station_occupancy(station, slot_dt, temp_c=30.0, rain=0):
    """Uses the trained HistGradientBoosting demand forecaster to predict occupancy."""
    df_row = pd.DataFrame([{
        "hour": slot_dt.hour,
        "is_weekend": 1 if slot_dt.weekday() >= 5 else 0,
        "power_kw": station["power_kw"],
        "chargers": station["chargers"],
        "area_traffic": station.get("area_traffic", 0.7),
        "temp_c": temp_c,
        "rain": int(bool(rain)),
        "price": station["price"],
    }])
    occ = float(np.clip(DEMAND_MODEL.predict(core.build_demand_features(df_row))[0], 0.04, 0.96))
    busy = min(station["chargers"], int(round(occ * station["chargers"])))
    wait_min = 0 if busy < station["chargers"] else int(round(12 + occ * 28))
    return occ, busy, wait_min


def booked_count(con, station_id, iso):
    return con.execute(
        "SELECT COUNT(*) c FROM bookings WHERE station_id=? AND slot_start=? AND status='CONFIRMED'",
        (station_id, iso),
    ).fetchone()["c"]


def slots_for(station, eta_min=0, hours=12, temp_c=30.0, rain=0):
    now = datetime.now()
    first = now.replace(minute=0, second=0, microsecond=0)
    arrival = now + timedelta(minutes=eta_min)
    out = []
    with db() as con:
        for i in range(hours):
            s = first + timedelta(hours=i)
            occ, busy, wait = predict_station_occupancy(station, s, temp_c=temp_c, rain=rain)
            iso = s.strftime("%Y-%m-%dT%H:00")
            booked = booked_count(con, station["id"], iso)
            free = max(0, station["chargers"] - busy - booked)
            wait_adj = 0 if free > 0 else wait + booked * 6
            label_demand = "Peak" if occ >= 0.72 else ("High" if occ >= 0.52 else ("Moderate" if occ >= 0.32 else "Low"))
            out.append({
                "start": iso,
                "label": s.strftime("%d %b, %I:%M %p"),
                "hour_label": s.strftime("%I %p").lstrip("0"),
                "free": free,
                "total": station["chargers"],
                "occupancy_pct": int(round(occ * 100)),
                "demand_level": label_demand,
                "wait_min": wait_adj,
                "feasible": (s + timedelta(hours=1)) > arrival,
            })
    return out


# ---- Multi-Stop EV Route Planner (Dijkstra over Charging Graph) ------------
def plan_ev_route(origin_lat, origin_lng, dest_lat, dest_lng, p, pred):
    """
    Finds the fastest feasible EV route from origin to destination using
    Dijkstra over the charging network if direct reachability fails.
    """
    vkey = p.get("vehicle", "nexon")
    if vkey not in core.VEHICLES:
        vkey = "nexon"
    v = core.VEHICLES[vkey]
    soc = float(p.get("soc", 80))
    soh = float(p.get("soh", 95)) / 100.0
    temp_c = float(p.get("temp", 30))
    rain = int(bool(p.get("rain", False)))
    avg_speed = min(max(float(p.get("speed", 50)), 25), 95)
    wh_km = pred["wh_km"]
    usable_wh = v["usable_kwh"] * soh * 1000.0
    full_range_km = usable_wh / wh_km
    target_soc = float(p.get("target_soc", 85))

    direct_km = core.haversine_km(origin_lat, origin_lng, dest_lat, dest_lng) * 1.28
    direct_arr_soc = soc - (direct_km / full_range_km * 100.0) if full_range_km > 0 else 0.0

    if direct_arr_soc >= 10.0:
        return {
            "direct_feasible": True,
            "total_distance_km": round(direct_km, 1),
            "total_time_min": int(round(direct_km / avg_speed * 60)),
            "arrival_soc": round(direct_arr_soc, 1),
            "stops": [],
            "total_charge_cost": 0,
            "message": f"Direct trip ({direct_km:.1f} km) is feasible with {direct_arr_soc:.1f}% arrival SOC.",
        }

    # Nodes: 0 = Origin, 1..N = STATIONS, N+1 = Destination
    N = len(STATIONS)
    DEST = N + 1
    coords = [(origin_lat, origin_lng)] + [(s["lat"], s["lng"]) for s in STATIONS] + [(dest_lat, dest_lng)]

    def dist_km(i, j):
        return core.haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1]) * 1.28

    # Dijkstra state: (total_time_min, node, current_soc, path_list, total_dist, total_cost)
    pq = [(0.0, 0, soc, [], 0.0, 0)]
    best_time = {}

    while pq:
        cur_t, u, cur_soc, path, tot_d, tot_c = heapq.heappop(pq)
        if u == DEST:
            return {
                "direct_feasible": False,
                "feasible": True,
                "total_distance_km": round(tot_d, 1),
                "total_time_min": int(round(cur_t)),
                "arrival_soc": round(cur_soc, 1),
                "stops": path,
                "total_charge_cost": tot_c,
                "message": f"Recommended {len(path)}-stop charging itinerary ({tot_d:.1f} km, ~{int(round(cur_t))} min total).",
            }

        state_key = (u, int(cur_soc // 5))
        if state_key in best_time and best_time[state_key] <= cur_t:
            continue
        best_time[state_key] = cur_t

        if len(path) >= 3:
            continue

        # Try going to Destination
        d_dest = dist_km(u, DEST)
        soc_needed_dest = (d_dest / full_range_km * 100.0) if full_range_km > 0 else 999
        if cur_soc - soc_needed_dest >= 8.0:
            drive_min = d_dest / avg_speed * 60.0
            heapq.heappush(pq, (cur_t + drive_min, DEST, cur_soc - soc_needed_dest, path, tot_d + d_dest, tot_c))

        # Try intermediate stations
        for idx, st in enumerate(STATIONS, start=1):
            if idx == u or any(stop["station_id"] == st["id"] for stop in path):
                continue
            d_st = dist_km(u, idx)
            soc_need = (d_st / full_range_km * 100.0) if full_range_km > 0 else 999
            arr_soc = cur_soc - soc_need
            if arr_soc < 5.0:
                continue

            drive_min = d_st / avg_speed * 60.0
            now_slot = slots_for(st, eta_min=int(round(cur_t + drive_min)), hours=1, temp_c=temp_c, rain=rain)[0]
            wait_min = now_slot["wait_min"]
            charge_to = max(target_soc, min(90.0, arr_soc + 45.0))
            kwh, chg_min, cost, _ = core.charge_estimate(
                vkey, st["power_kw"], arr_soc, charge_to, soh, st["price"], temp_c=temp_c
            )
            stop_info = {
                "station_id": st["id"],
                "name": st["name"],
                "lat": st["lat"],
                "lng": st["lng"],
                "leg_km": round(d_st, 1),
                "arrival_soc": round(arr_soc, 1),
                "charge_to_soc": round(charge_to, 1),
                "charge_kwh": kwh,
                "wait_min": wait_min,
                "charge_min": chg_min,
                "cost": cost,
            }
            heapq.heappush(
                pq,
                (
                    cur_t + drive_min + wait_min + chg_min,
                    idx,
                    charge_to,
                    path + [stop_info],
                    tot_d + d_st,
                    tot_c + cost,
                ),
            )

    return {
        "direct_feasible": False,
        "feasible": False,
        "total_distance_km": round(direct_km, 1),
        "stops": [],
        "message": "Destination exceeds reachable charging corridor from current SOC. Charge locally first.",
    }


# ---- QR Code SVG Pass Generator --------------------------------------------
def build_qr_svg(payload_text):
    """Generates a crisp inline SVG QR code using qrcode if installed, else deterministic grid."""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1, box_size=1)
        qr.add_data(payload_text)
        qr.make(fit=True)
        matrix = qr.get_matrix()
    except Exception:
        # Lightweight deterministic 15x15 matrix fallback
        h = abs(hash(payload_text))
        matrix = [[((h >> ((r * 15 + c) % 31)) & 1) == 1 for c in range(15)] for r in range(15)]

    n = len(matrix)
    rects = []
    for r in range(n):
        for c in range(n):
            if matrix[r][c]:
                rects.append(f'<rect x="{c}" y="{r}" width="1" height="1"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" '
        f'width="110" height="110" shape-rendering="crispEdges">'
        f'<rect width="{n}" height="{n}" fill="#ffffff"/>'
        f'<g fill="#0f172a">{"".join(rects)}</g></svg>'
    )


# ---- HTML Page Routes ------------------------------------------------------
@app.get("/")
def home():
    return render_template("index.html")


@app.get("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")


@app.get("/stations")
def stations_page():
    return render_template("stations.html")


@app.get("/bookings-page")
def bookings_page():
    return render_template("bookings.html")


@app.get("/insights")
def insights_page():
    return render_template("insights.html")


# ---- REST API Endpoints ----------------------------------------------------
@app.get("/api/config")
def config():
    return jsonify({
        "vehicles": core.VEHICLES,
        "locations": PRESET_LOCATIONS,
        "destinations": DESTINATION_PRESETS,
        "calibration": {
            "factor": get_driver_calibration()[0],
            "trips": get_driver_calibration()[1],
        },
    })


@app.get("/api/metrics")
def metrics():
    return jsonify(METRICS)


@app.get("/api/environment")
def environment():
    """Fetches live weather (temp, wind, rain) & elevation from Open-Meteo."""
    lat = float(request.args.get("lat", 17.44))
    lng = float(request.args.get("lng", 78.38))
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lng}"
        "&current=temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m"
    )
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cur = data.get("current", {})
        return jsonify({
            "ok": True,
            "temp_c": round(float(cur.get("temperature_2m", 30.0)), 1),
            "precipitation_mm": float(cur.get("precipitation", 0.0)),
            "rain": float(cur.get("precipitation", 0.0)) > 0.1,
            "wind_kmh": round(float(cur.get("wind_speed_10m", 8.0)), 1),
            "humidity_pct": cur.get("relative_humidity_2m"),
            "elevation_m": data.get("elevation", 540),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502


@app.post("/api/analyze")
def analyze():
    p = request.get_json(force=True)
    lat = float(p.get("lat", 17.48))
    lng = float(p.get("lng", 78.42))
    soc = float(p.get("soc", 35))
    soh = float(p.get("soh", 95)) / 100.0
    target = float(p.get("target_soc", 80))
    vkey = p.get("vehicle", "nexon")
    if vkey not in core.VEHICLES:
        vkey = "nexon"
    avg_speed = min(max(float(p.get("speed", 50)), 20), 110)
    temp_c = float(p.get("temp", 30))
    rain = int(bool(p.get("rain", False)))

    pred = predict_range_full(p)
    r = pred["row"]
    rng_km = pred["range_km"]
    static_km = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0 / r["base_wh_km"])
    reserve_mult = max(soc - 10.0, 0.0) / soc if soc > 0 else 0.0
    safe_km = rng_km * reserve_mult
    safe_p10_km = pred["range_p10"] * reserve_mult

    result = {
        "model_name": MODEL_BUNDLE.get("name", "Stacking Ensemble"),
        "consumption_wh_km": round(pred["wh_km"], 1),
        "range_km": round(rng_km, 1),
        "range_p10_km": round(pred["range_p10"], 1),
        "range_p90_km": round(pred["range_p90"], 1),
        "safe_range_km": round(safe_km, 1),
        "safe_p10_km": round(safe_p10_km, 1),
        "static_range_km": round(static_km, 1),
        "calibration_factor": pred["calibration_factor"],
        "calibration_trips": pred["calibration_trips"],
        "physics_breakdown": pred["physics_breakdown"],
        "impacts": factor_impacts(p, rng_km),
        "eco_tips": eco_recommendations(p, rng_km),
        "speed_curve": speed_efficiency_curve(p),
    }

    trip = float(p.get("trip_km") or 0)
    if trip > 0:
        result["trip"] = {
            "km": trip,
            "reachable": safe_km >= trip,
            "confident_reachable": safe_p10_km >= trip,
            "margin_km": round(safe_km - trip, 1),
        }

    # Optional destination multi-stop route planning
    if p.get("dest_lat") is not None and p.get("dest_lng") is not None:
        result["route_plan"] = plan_ev_route(
            lat, lng, float(p["dest_lat"]), float(p["dest_lng"]), p, pred
        )

    stations = []
    for s in STATIONS:
        d = core.haversine_km(lat, lng, s["lat"], s["lng"]) * 1.28
        arr_soc = soc * (1.0 - d / rng_km) if rng_km > 0 else 0.0
        arr_soc_p10 = soc * (1.0 - d / pred["range_p10"]) if pred["range_p10"] > 0 else 0.0
        eta = d / avg_speed * 60.0
        now_slot = slots_for(s, eta_min=0, hours=1, temp_c=temp_c, rain=rain)[0]
        kwh, mins, cost, curve = core.charge_estimate(
            vkey, s["power_kw"], max(arr_soc, 0.0), target, soh, s["price"], temp_c=temp_c
        )
        wait = now_slot["wait_min"]
        item = {
            **s,
            "distance_km": round(d, 1),
            "eta_min": int(round(eta)),
            "arrival_soc": round(arr_soc, 1),
            "arrival_soc_p10": round(arr_soc_p10, 1),
            "reachable": arr_soc >= 5.0,
            "confident_reachable": arr_soc_p10 >= 5.0,
            "free_now": now_slot["free"],
            "occupancy_pct": now_slot["occupancy_pct"],
            "demand_level": now_slot["demand_level"],
            "wait_min": wait,
            "charge_min": mins,
            "charge_kwh": kwh,
            "cost": cost,
            "charge_curve": curve,
            "score": round(eta + wait + mins + 0.1 * cost, 1),
        }
        stations.append(item)

    stations.sort(key=lambda s: (not s["reachable"], s["score"]))
    for s in stations:
        s["recommended"] = False
    if stations and stations[0]["reachable"]:
        stations[0]["recommended"] = True
    result["stations"] = stations
    return jsonify(result)


@app.post("/api/route-plan")
def route_plan_endpoint():
    p = request.get_json(force=True)
    pred = predict_range_full(p)
    plan = plan_ev_route(
        float(p["lat"]), float(p["lng"]),
        float(p["dest_lat"]), float(p["dest_lng"]),
        p, pred,
    )
    return jsonify(plan)


@app.get("/api/slots/<sid>")
def slots(sid):
    s = STATION_BY_ID.get(sid)
    if not s:
        return jsonify({"error": "Unknown station"}), 404
    eta = int(request.args.get("eta", 0))
    temp_c = float(request.args.get("temp", 30.0))
    rain = int(request.args.get("rain", 0))
    return jsonify({
        "station": s,
        "slots": slots_for(s, eta_min=eta, hours=12, temp_c=temp_c, rain=rain),
    })


@app.post("/api/book")
def book():
    b = request.get_json(force=True)
    s = STATION_BY_ID.get(b.get("station_id"))
    if not s or not b.get("slot_start") or not str(b.get("driver", "")).strip():
        return jsonify({"error": "Please select a station, a slot, and enter driver name."}), 400
    vkey = b.get("vehicle", "nexon")
    if vkey not in core.VEHICLES:
        vkey = "nexon"
    temp_c = float(b.get("temp", 30.0))
    rain = int(bool(b.get("rain", False)))
    kwh, mins, cost, _ = core.charge_estimate(
        vkey, s["power_kw"], float(b.get("arrival_soc", 20)),
        float(b.get("target_soc", 80)), float(b.get("soh", 95)) / 100.0, s["price"], temp_c=temp_c,
    )
    with db() as con:
        slot_dt = datetime.strptime(b["slot_start"], "%Y-%m-%dT%H:00")
        _, busy, _ = predict_station_occupancy(s, slot_dt, temp_c=temp_c, rain=rain)
        free = s["chargers"] - busy - booked_count(con, s["id"], b["slot_start"])
        if free <= 0:
            return jsonify({"error": "Sorry, this slot is full. Please choose another slot."}), 409
        code = "EV" + secrets.token_hex(3).upper()
        con.execute(
            """INSERT INTO bookings(code,station_id,slot_start,driver,vehicle,plate,arrival_soc,target_soc,
               kwh,minutes,cost,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                code, s["id"], b["slot_start"], b["driver"].strip(), core.VEHICLES[vkey]["name"],
                b.get("plate", "").strip().upper(), b.get("arrival_soc"), b.get("target_soc"),
                kwh, mins, cost, datetime.now().isoformat(timespec="seconds"),
            ),
        )
    return jsonify({
        "code": code,
        "station": s["name"],
        "slot": slot_dt.strftime("%d %b %Y, %I:%M %p"),
        "kwh": kwh,
        "minutes": mins,
        "cost": cost,
        "qr_url": f"/api/qr/{code}",
    })


@app.get("/api/bookings")
def bookings():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM bookings ORDER BY id DESC LIMIT 50")]
    for r in rows:
        st = STATION_BY_ID.get(r["station_id"], {})
        r["station_name"] = st.get("name", r["station_id"])
        r["qr_url"] = f"/api/qr/{r['code']}"
    return jsonify(rows)


@app.post("/api/cancel/<code>")
def cancel(code):
    with db() as con:
        cur = con.execute(
            "UPDATE bookings SET status='CANCELLED' WHERE code=? AND status='CONFIRMED'", (code,)
        )
    return jsonify({"cancelled": cur.rowcount > 0})


@app.get("/api/qr/<code>")
def qr_pass(code):
    with db() as con:
        row = con.execute("SELECT * FROM bookings WHERE code=?", (code,)).fetchone()
    if not row:
        payload = f"EVFLOW:{code}"
    else:
        payload = f"EVFLOW|{row['code']}|{row['station_id']}|{row['slot_start']}|{row['kwh']}kWh"
    return Response(build_qr_svg(payload), mimetype="image/svg+xml")


@app.route("/api/calibrate", methods=["GET", "POST", "DELETE"])
def calibrate():
    if request.method == "DELETE":
        with db() as con:
            con.execute("DELETE FROM trip_logs")
        return jsonify({"reset": True, "factor": 1.0, "trips": 0})

    if request.method == "POST":
        b = request.get_json(force=True)
        vkey = b.get("vehicle", "nexon")
        if vkey not in core.VEHICLES:
            vkey = "nexon"
        pred_wh = max(60.0, float(b.get("predicted_wh_km", 160)))
        actual_wh = max(60.0, float(b.get("actual_wh_km", 160)))
        dist = max(1.0, float(b.get("distance_km", 25)))
        ratio = float(np.clip(actual_wh / pred_wh, 0.75, 1.35))
        with db() as con:
            con.execute(
                """INSERT INTO trip_logs(vehicle,predicted_wh_km,actual_wh_km,distance_km,temp_c,style,ratio,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    vkey, pred_wh, actual_wh, dist, float(b.get("temp", 30)),
                    b.get("style", "normal"), ratio, datetime.now().isoformat(timespec="seconds"),
                ),
            )
    with db() as con:
        logs = [dict(r) for r in con.execute("SELECT * FROM trip_logs ORDER BY id DESC LIMIT 10")]
    factor, count = get_driver_calibration()
    return jsonify({"factor": round(factor, 3), "trips": count, "logs": logs})


@app.post("/api/batch-predict")
def batch_predict():
    """Batch CSV telemetry predictor for fleet & dataset evaluation."""
    payload = request.get_json(force=True)
    csv_text = payload.get("csv", "").strip()
    if not csv_text:
        return jsonify({"error": "No CSV content provided."}), 400
    try:
        df_in = pd.read_csv(io.StringIO(csv_text)).head(200)
    except Exception as exc:
        return jsonify({"error": f"Invalid CSV: {exc}"}), 400

    rows = [core.params_to_row(rec).iloc[0] for rec in df_in.to_dict(orient="records")]
    df_norm = pd.DataFrame(rows)
    X = core.build_features(df_norm)
    wh_p50, wh_low, wh_high = _bundle_predict(X)

    results = []
    for i in range(len(df_norm)):
        r = df_norm.iloc[i]
        avail_wh = float(r["soc"] / 100.0 * r["usable_kwh"] * r["soh"] * 1000.0)
        rng_p50 = avail_wh / float(wh_p50[i])
        rng_p10 = avail_wh / float(wh_high[i])
        rng_p90 = avail_wh / float(wh_low[i])
        results.append({
            "row": i + 1,
            "vehicle": core.VEHICLES[r["vehicle"]]["name"],
            "soc": float(r["soc"]),
            "speed": float(r["avg_speed"]),
            "temp_c": float(r["temp_c"]),
            "wh_km": round(float(wh_p50[i]), 1),
            "range_p10_km": round(rng_p10, 1),
            "range_p50_km": round(rng_p50, 1),
            "range_p90_km": round(rng_p90, 1),
        })
    return jsonify({"count": len(results), "predictions": results})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  EV Flow Advanced Predictor running at  http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)
