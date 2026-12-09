"""
ev_core.py - Physics-Informed EV Telemetry, Charging & Feature Engine
EV Flow: Advanced ML Range Predictor & Intelligent Charging Platform

Contains:
  1. Expanded EV fleet specs (aerodynamics, mass, rolling resistance, regen, thermal)
  2. Longitudinal vehicle dynamics + battery electro-thermal consumption model
  3. Telemetry & station-demand dataset generators
  4. Physics-aware feature engineering (30 features for range, 10 for demand)
  5. Non-linear CC-CV fast charging taper & cold-gate curve estimator
  6. Geospatial & multi-stop graph routing helpers
"""
import math
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. REAL-WORLD EV FLEET SPECIFICATIONS
# ----------------------------------------------------------------------------
VEHICLES = {
    "nexon": {
        "name": "Tata Nexon EV 45",
        "segment": "Compact SUV",
        "capacity_kwh": 45.0,
        "usable_kwh": 43.2,
        "base_wh_km": 148,
        "max_dc_kw": 60,
        "mass_kg": 1400,
        "cd_a": 0.785,           # Cd (0.33) * Frontal Area (2.38 m^2)
        "crr": 0.0095,
        "drivetrain_eff": 0.90,
        "regen_eff": 0.68,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "rated_km": 350,
    },
    "tiago": {
        "name": "Tata Tiago EV LR",
        "segment": "Hatchback",
        "capacity_kwh": 24.0,
        "usable_kwh": 23.0,
        "base_wh_km": 122,
        "max_dc_kw": 25,
        "mass_kg": 1180,
        "cd_a": 0.731,
        "crr": 0.0095,
        "drivetrain_eff": 0.89,
        "regen_eff": 0.62,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "rated_km": 250,
    },
    "punch": {
        "name": "Tata Punch EV LR",
        "segment": "Micro SUV",
        "capacity_kwh": 35.0,
        "usable_kwh": 33.6,
        "base_wh_km": 132,
        "max_dc_kw": 50,
        "mass_kg": 1320,
        "cd_a": 0.775,
        "crr": 0.0095,
        "drivetrain_eff": 0.90,
        "regen_eff": 0.65,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "rated_km": 315,
    },
    "zs": {
        "name": "MG ZS EV",
        "segment": "Mid SUV",
        "capacity_kwh": 50.3,
        "usable_kwh": 48.3,
        "base_wh_km": 164,
        "max_dc_kw": 76,
        "mass_kg": 1610,
        "cd_a": 0.787,
        "crr": 0.0092,
        "drivetrain_eff": 0.91,
        "regen_eff": 0.70,
        "chemistry": "NMC",
        "is_lfp": 0,
        "heat_pump": 0,
        "rated_km": 390,
    },
    "xuv400": {
        "name": "Mahindra XUV400 Pro",
        "segment": "Compact SUV",
        "capacity_kwh": 39.4,
        "usable_kwh": 37.8,
        "base_wh_km": 158,
        "max_dc_kw": 50,
        "mass_kg": 1580,
        "cd_a": 0.854,
        "crr": 0.0098,
        "drivetrain_eff": 0.89,
        "regen_eff": 0.65,
        "chemistry": "NMC",
        "is_lfp": 0,
        "heat_pump": 0,
        "rated_km": 310,
    },
    "byd_atto3": {
        "name": "BYD Atto 3",
        "segment": "Crossover SUV",
        "capacity_kwh": 60.5,
        "usable_kwh": 58.1,
        "base_wh_km": 155,
        "max_dc_kw": 88,
        "mass_kg": 1750,
        "cd_a": 0.719,
        "crr": 0.0088,
        "drivetrain_eff": 0.92,
        "regen_eff": 0.74,
        "chemistry": "LFP Blade",
        "is_lfp": 1,
        "heat_pump": 1,
        "rated_km": 460,
    },
    "ioniq5": {
        "name": "Hyundai Ioniq 5 RWD",
        "segment": "800V Flagship",
        "capacity_kwh": 72.6,
        "usable_kwh": 69.7,
        "base_wh_km": 168,
        "max_dc_kw": 220,
        "mass_kg": 1985,
        "cd_a": 0.743,
        "crr": 0.0085,
        "drivetrain_eff": 0.93,
        "regen_eff": 0.78,
        "chemistry": "NMC 800V",
        "is_lfp": 0,
        "heat_pump": 1,
        "rated_km": 520,
    },
    "model3": {
        "name": "Tesla Model 3 RWD",
        "segment": "Aero Sedan",
        "capacity_kwh": 60.0,
        "usable_kwh": 57.5,
        "base_wh_km": 136,
        "max_dc_kw": 170,
        "mass_kg": 1765,
        "cd_a": 0.486,
        "crr": 0.0080,
        "drivetrain_eff": 0.94,
        "regen_eff": 0.80,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 1,
        "rated_km": 513,
    },
}

ROADS = ["city", "highway", "hilly"]
STYLES = ["eco", "normal", "aggressive"]

FEATURES = [
    # Vehicle & battery state
    "soc", "capacity_kwh", "usable_kwh", "base_wh_km", "soh",
    "mass_kg", "cd_a", "heat_pump", "is_lfp",
    # Kinematics & driver controls
    "avg_speed", "traffic", "regen_level", "load_kg", "tire_psi_delta",
    # Environment & topography
    "temp_c", "rain", "wind_kmh", "grade_pct", "ac_on", "aux_kw",
    # Engineered physics interaction terms
    "speed_sq", "headwind_eff", "temp_dev", "grade_load", "hvac_intensity",
    # Road & style one-hot
    "road_city", "road_highway", "road_hilly",
    "style_eco", "style_normal", "style_aggressive",
]

DEMAND_FEATURES = [
    "hour_sin", "hour_cos", "is_weekend", "power_kw", "chargers",
    "area_traffic", "temp_c", "rain", "price", "is_peak_hour",
]


# ----------------------------------------------------------------------------
# 2. LONGITUDINAL VEHICLE DYNAMICS + ELECTRO-THERMAL PHYSICS MODEL
# ----------------------------------------------------------------------------
def physics_consumption_breakdown(
    soc, soh, capacity_kwh, base_wh_km, mass_kg, cd_a, crr, drivetrain_eff,
    regen_eff, heat_pump, is_lfp, avg_speed, traffic, temp_c, rain,
    wind_kmh, grade_pct, load_kg, tire_psi_delta, regen_level, ac_on, aux_kw,
    road, style
):
    """
    Computes physically grounded energy consumption (Wh/km) and decomposes it
    into aerodynamic drag, rolling resistance, grade/elevation, stop-and-go
    kinetic losses, HVAC/aux, thermal battery losses, and regen recovery.
    Works seamlessly on both numpy arrays and Python scalars.
    """
    g = 9.81
    speed = np.maximum(np.asarray(avg_speed, dtype=float), 10.0)
    v_ms = speed / 3.6
    wind_ms = np.asarray(wind_kmh, dtype=float) / 3.6
    v_air = np.maximum(v_ms + wind_ms, 1.0)

    temp = np.asarray(temp_c, dtype=float)
    soc_a = np.asarray(soc, dtype=float)
    soh_a = np.asarray(soh, dtype=float)
    traffic_a = np.asarray(traffic, dtype=float)
    rain_a = np.asarray(rain, dtype=float)
    grade = np.asarray(grade_pct, dtype=float)
    total_mass = np.asarray(mass_kg, dtype=float) + np.asarray(load_kg, dtype=float)
    psi_delta = np.asarray(tire_psi_delta, dtype=float)
    regen_lvl = np.asarray(regen_level, dtype=float)
    ac_a = np.asarray(ac_on, dtype=float)
    aux_a = np.asarray(aux_kw, dtype=float)
    hp = np.asarray(heat_pump, dtype=float)
    lfp = np.asarray(is_lfp, dtype=float)
    eff = np.asarray(drivetrain_eff, dtype=float)
    r_eff_base = np.asarray(regen_eff, dtype=float)

    road_arr = np.asarray(road)
    style_arr = np.asarray(style)

    # Air density scales inversely with absolute temperature (cold air = higher drag)
    air_rho = 1.225 * (288.15 / np.maximum(temp + 273.15, 240.0))
    # Wh/km = Force(N) / (3.6 * drivetrain_eff)
    aero_wh = (0.5 * air_rho * np.asarray(cd_a, dtype=float) * (v_air ** 2)) / (3.6 * eff)

    # Rolling resistance rises with wet road, under-inflated tires, and rough city roads
    under_psi = np.maximum(0.0, -psi_delta)
    over_psi = np.maximum(0.0, psi_delta)
    crr_eff = (
        np.asarray(crr, dtype=float)
        * (1.0 + 0.08 * rain_a)
        * (1.0 + 0.018 * under_psi - 0.004 * np.minimum(over_psi, 4.0))
        * np.where(road_arr == "city", 1.04, np.where(road_arr == "hilly", 1.07, 1.0))
    )
    theta = np.arctan(grade / 100.0)
    roll_wh = (total_mass * g * crr_eff * np.cos(theta)) / (3.6 * eff)

    # Effective regenerative braking efficiency (capped at high SOC and cold battery)
    soc_regen_cap = np.where(soc_a > 92.0, np.maximum(0.25, 1.0 - (soc_a - 92.0) * 0.08), 1.0)
    cold_regen_cap = np.where(temp < 10.0, np.maximum(0.45, 1.0 - (10.0 - temp) * 0.03), 1.0)
    style_regen_bonus = np.select(
        [style_arr == "eco", style_arr == "aggressive"], [1.06, 0.85], 1.0
    )
    regen_actual = np.clip(
        r_eff_base * (0.20 + 0.267 * regen_lvl) * soc_regen_cap * cold_regen_cap * style_regen_bonus,
        0.0, 0.85,
    )

    # Gravitational grade + hilly undulation hysteresis
    grade_force_wh = (total_mass * g * np.sin(theta)) / 3.6
    grade_wh = np.where(
        grade >= 0.0,
        grade_force_wh / eff,
        grade_force_wh * regen_actual,
    )
    hilly_undulation_wh = np.where(
        road_arr == "hilly",
        0.07 * (total_mass * g * 0.045 / 3.6) * (1.0 - regen_actual * eff),
        0.0,
    )
    grade_wh = grade_wh + hilly_undulation_wh

    # Stop-and-go kinetic acceleration energy minus regenerative braking recovery
    style_accel = np.select([style_arr == "eco", style_arr == "aggressive"], [0.76, 1.42], 1.0)
    road_stops = np.select([road_arr == "city", road_arr == "hilly"], [1.25, 0.95], 0.35)
    gross_accel_wh = (
        (total_mass / 1500.0) * (14.0 + 34.0 * traffic_a) * road_stops * style_accel / eff
    )
    regen_recovered_wh = gross_accel_wh * 0.58 * regen_actual
    traffic_net_wh = gross_accel_wh - regen_recovered_wh

    # Battery internal resistance & thermal conditioning losses
    cold_delta = np.maximum(0.0, 20.0 - temp)
    hot_delta = np.maximum(0.0, temp - 34.0)
    lfp_cold_mult = np.where(lfp > 0.5, 1.28, 1.0)
    soh_penalty = 1.0 + 0.35 * (1.0 - soh_a)
    base_traction = np.maximum(aero_wh + roll_wh + traffic_net_wh, 40.0)
    thermal_mult = (0.0085 * cold_delta * lfp_cold_mult + 0.0035 * hot_delta) * soh_penalty
    thermal_loss_wh = base_traction * thermal_mult

    # HVAC (cooling vs heating with Heat Pump COP advantage) + auxiliary electronics
    cool_kw = np.maximum(0.0, temp - 23.0) * 0.145
    heat_kw_ptc = np.maximum(0.0, 19.0 - temp) * 0.24
    heat_kw = np.where(hp > 0.5, heat_kw_ptc * 0.45, heat_kw_ptc)
    hvac_kw = np.minimum(4.2, ac_a * (0.35 + cool_kw + heat_kw))
    hvac_aux_wh = (hvac_kw + aux_a) * 1000.0 / speed

    # Calibration alignment to vehicle base drivetrain/tire signature
    total_wh = np.maximum(
        aero_wh + roll_wh + grade_wh + traffic_net_wh + thermal_loss_wh + hvac_aux_wh,
        65.0,
    )

    return {
        "total_wh_km": total_wh,
        "aero_wh_km": aero_wh,
        "rolling_wh_km": roll_wh,
        "grade_wh_km": grade_wh,
        "traffic_net_wh_km": traffic_net_wh,
        "regen_recovered_wh_km": regen_recovered_wh,
        "thermal_loss_wh_km": thermal_loss_wh,
        "hvac_aux_wh_km": hvac_aux_wh,
    }


def true_consumption_wh_km(
    soc, soh, capacity_kwh, base_wh_km, mass_kg, cd_a, crr, drivetrain_eff,
    regen_eff, heat_pump, is_lfp, avg_speed, traffic, temp_c, rain,
    wind_kmh, grade_pct, load_kg, tire_psi_delta, regen_level, ac_on, aux_kw,
    road, style
):
    return physics_consumption_breakdown(
        soc, soh, capacity_kwh, base_wh_km, mass_kg, cd_a, crr, drivetrain_eff,
        regen_eff, heat_pump, is_lfp, avg_speed, traffic, temp_c, rain,
        wind_kmh, grade_pct, load_kg, tire_psi_delta, regen_level, ac_on, aux_kw,
        road, style
    )["total_wh_km"]


# ----------------------------------------------------------------------------
# 3. SYNTHETIC TELEMETRY & STATION DEMAND DATASET GENERATORS
# ----------------------------------------------------------------------------
def generate_dataset(n=15000, seed=42):
    """Generates realistic physics-grounded EV trip telemetry rows."""
    rng = np.random.default_rng(seed)
    keys = list(VEHICLES.keys())
    vkey = rng.choice(keys, n)

    cap = np.array([VEHICLES[k]["capacity_kwh"] for k in vkey])
    usable = np.array([VEHICLES[k]["usable_kwh"] for k in vkey])
    base = np.array([VEHICLES[k]["base_wh_km"] for k in vkey])
    mass = np.array([VEHICLES[k]["mass_kg"] for k in vkey])
    cd_a = np.array([VEHICLES[k]["cd_a"] for k in vkey])
    crr = np.array([VEHICLES[k]["crr"] for k in vkey])
    drv_eff = np.array([VEHICLES[k]["drivetrain_eff"] for k in vkey])
    reg_eff = np.array([VEHICLES[k]["regen_eff"] for k in vkey])
    hp = np.array([VEHICLES[k]["heat_pump"] for k in vkey])
    is_lfp = np.array([VEHICLES[k]["is_lfp"] for k in vkey])

    soc = rng.uniform(8, 100, n)
    soh = rng.uniform(0.76, 1.0, n)
    road = rng.choice(ROADS, n, p=[0.48, 0.35, 0.17])
    traffic = np.clip(rng.beta(2, 3, n), 0, 1)
    base_sp = np.select([road == "city", road == "highway"], [44, 92], 54)
    speed = np.clip(base_sp - 30 * traffic + rng.normal(0, 7, n), 12, 125)
    temp = rng.uniform(-2, 46, n)
    rain = (rng.random(n) < 0.20).astype(int)
    wind_kmh = np.clip(rng.normal(0, 14, n), -35, 40)
    grade_pct = np.where(
        road == "hilly",
        np.clip(rng.normal(0.4, 3.2, n), -8, 8),
        np.clip(rng.normal(0.0, 0.9, n), -3, 3),
    )
    style = rng.choice(STYLES, n, p=[0.25, 0.53, 0.22])
    load = rng.uniform(0, 460, n)
    tire_psi_delta = np.clip(rng.normal(-1.2, 2.6, n), -10, 4)
    regen_level = rng.choice([0, 1, 2, 3], n, p=[0.05, 0.20, 0.45, 0.30])
    ac_on = (rng.random(n) < np.where((temp > 26) | (temp < 15), 0.84, 0.32)).astype(int)
    aux_kw = np.clip(rng.normal(0.45, 0.18, n), 0.2, 1.4)

    wh = true_consumption_wh_km(
        soc, soh, cap, base, mass, cd_a, crr, drv_eff, reg_eff, hp, is_lfp,
        speed, traffic, temp, rain, wind_kmh, grade_pct, load, tire_psi_delta,
        regen_level, ac_on, aux_kw, road, style
    )
    # Realistic sensor + asphalt + micro-acceleration noise (~3.5%)
    wh = np.maximum(wh * rng.lognormal(0, 0.035, n), 60.0)
    range_km = (soc / 100.0) * usable * soh * 1000.0 / wh

    return pd.DataFrame({
        "vehicle": vkey,
        "soc": soc.round(1),
        "capacity_kwh": cap,
        "usable_kwh": usable,
        "base_wh_km": base,
        "soh": soh.round(3),
        "mass_kg": mass,
        "cd_a": cd_a,
        "heat_pump": hp,
        "is_lfp": is_lfp,
        "avg_speed": speed.round(1),
        "traffic": traffic.round(2),
        "temp_c": temp.round(1),
        "rain": rain,
        "wind_kmh": wind_kmh.round(1),
        "grade_pct": grade_pct.round(2),
        "road": road,
        "style": style,
        "load_kg": load.round(0),
        "tire_psi_delta": tire_psi_delta.round(1),
        "regen_level": regen_level,
        "ac_on": ac_on,
        "aux_kw": aux_kw.round(2),
        "consumption_wh_km": wh.round(1),
        "range_km": range_km.round(1),
    })


def generate_demand_dataset(n=8000, seed=101):
    """Generates station-hour occupancy & queue demand data for ML forecasting."""
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, n)
    is_weekend = (rng.random(n) < (2 / 7)).astype(int)
    power_kw = rng.choice([22, 30, 50, 60, 120], n, p=[0.22, 0.25, 0.25, 0.15, 0.13])
    chargers = rng.choice([3, 4, 5, 6, 8, 10], n)
    area_traffic = rng.uniform(0.42, 0.90, n)
    temp_c = rng.uniform(10, 44, n)
    rain = (rng.random(n) < 0.18).astype(int)
    price = rng.uniform(13, 22, n)

    # Morning & evening peaks + weekend afternoon mall/highway surge
    morning_peak = np.exp(-0.5 * ((hour - 9.5) / 1.8) ** 2) * (1 - 0.35 * is_weekend)
    evening_peak = np.exp(-0.5 * ((hour - 18.5) / 2.2) ** 2)
    weekend_midday = np.exp(-0.5 * ((hour - 14.0) / 2.8) ** 2) * is_weekend * 0.55
    base_occ = (
        0.14
        + 0.44 * morning_peak
        + 0.52 * evening_peak
        + 0.35 * weekend_midday
        + 0.18 * area_traffic
        + 0.08 * rain
        + 0.06 * (power_kw >= 50)
        - 0.012 * (price - 16.0)
        + 0.004 * np.maximum(0.0, temp_c - 32.0)
    )
    occupancy = np.clip(base_occ + rng.normal(0, 0.07, n), 0.02, 0.99)

    return pd.DataFrame({
        "hour": hour,
        "is_weekend": is_weekend,
        "power_kw": power_kw,
        "chargers": chargers,
        "area_traffic": area_traffic.round(2),
        "temp_c": temp_c.round(1),
        "rain": rain,
        "price": price.round(1),
        "occupancy_rate": occupancy.round(3),
    })


# ----------------------------------------------------------------------------
# 4. FEATURE BUILDERS (SHARED BY TRAINING AND LIVE PREDICTION)
# ----------------------------------------------------------------------------
def build_features(df):
    X = pd.DataFrame(index=df.index)
    numeric_cols = [
        "soc", "capacity_kwh", "usable_kwh", "base_wh_km", "soh",
        "mass_kg", "cd_a", "heat_pump", "is_lfp",
        "avg_speed", "traffic", "regen_level", "load_kg", "tire_psi_delta",
        "temp_c", "rain", "wind_kmh", "grade_pct", "ac_on", "aux_kw",
    ]
    for c in numeric_cols:
        X[c] = df[c].astype(float)

    # Physics-informed engineered features
    X["speed_sq"] = (X["avg_speed"] / 100.0) ** 2
    X["headwind_eff"] = X["avg_speed"] + X["wind_kmh"]
    X["temp_dev"] = np.abs(X["temp_c"] - 22.0)
    X["grade_load"] = X["grade_pct"] * (X["mass_kg"] + X["load_kg"]) / 1000.0
    X["hvac_intensity"] = X["ac_on"] * X["temp_dev"] / np.maximum(X["avg_speed"], 15.0)

    for r in ROADS:
        X[f"road_{r}"] = (df["road"] == r).astype(float)
    for s in STYLES:
        X[f"style_{s}"] = (df["style"] == s).astype(float)
    return X[FEATURES]


def build_demand_features(df):
    X = pd.DataFrame(index=df.index)
    rad = 2.0 * np.pi * df["hour"].astype(float) / 24.0
    X["hour_sin"] = np.sin(rad)
    X["hour_cos"] = np.cos(rad)
    for c in ["is_weekend", "power_kw", "chargers", "area_traffic", "temp_c", "rain", "price"]:
        X[c] = df[c].astype(float)
    h = df["hour"].astype(int)
    X["is_peak_hour"] = (((h >= 8) & (h <= 11)) | ((h >= 17) & (h <= 21))).astype(float)
    return X[DEMAND_FEATURES]


def params_to_row(p):
    """Convert a web/API request dict into a single-row DataFrame."""
    vkey = p.get("vehicle", "nexon")
    if vkey not in VEHICLES:
        vkey = "nexon"
    v = VEHICLES[vkey]
    soh_raw = float(p.get("soh", 95))
    soh = soh_raw / 100.0 if soh_raw > 1.5 else soh_raw
    traffic_raw = float(p.get("traffic", 40))
    traffic = traffic_raw / 100.0 if traffic_raw > 1.0 else traffic_raw
    row = {
        "vehicle": vkey,
        "soc": float(p.get("soc", 80)),
        "capacity_kwh": v["capacity_kwh"],
        "usable_kwh": v["usable_kwh"],
        "base_wh_km": v["base_wh_km"],
        "soh": float(np.clip(soh, 0.5, 1.0)),
        "mass_kg": v["mass_kg"],
        "cd_a": v["cd_a"],
        "heat_pump": v["heat_pump"],
        "is_lfp": v["is_lfp"],
        "avg_speed": float(p.get("speed", 50)),
        "traffic": float(np.clip(traffic, 0.0, 1.0)),
        "temp_c": float(p.get("temp", 30)),
        "rain": int(bool(p.get("rain", False))),
        "wind_kmh": float(p.get("wind_kmh", 0)),
        "grade_pct": float(p.get("grade_pct", 0)),
        "road": p.get("road", "city") if p.get("road") in ROADS else "city",
        "style": p.get("style", "normal") if p.get("style") in STYLES else "normal",
        "load_kg": float(p.get("load", 80)),
        "tire_psi_delta": float(p.get("tire_psi_delta", 0)),
        "regen_level": int(np.clip(float(p.get("regen_level", 2)), 0, 3)),
        "ac_on": int(bool(p.get("ac", True))),
        "aux_kw": float(p.get("aux_kw", 0.45)),
    }
    return pd.DataFrame([row])


# ----------------------------------------------------------------------------
# 5. GEOSPATIAL & NON-LINEAR CC-CV CHARGING CURVE HELPERS
# ----------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def cc_cv_power_factor(soc_pct, is_lfp=1):
    """Piecewise CC-CV charging power taper curve as a fraction of peak DC power."""
    if soc_pct < 50:
        return 1.0
    if soc_pct < 75:
        return 1.0 - (soc_pct - 50) / 25.0 * (0.22 if is_lfp else 0.28)
    if soc_pct < 90:
        base = 0.78 if is_lfp else 0.72
        return base - (soc_pct - 75) / 15.0 * 0.36
    return max(0.14, 0.36 - (soc_pct - 90) / 10.0 * 0.22)


def charge_estimate(vehicle_key, station_kw, from_soc, to_soc, soh, price, temp_c=28.0):
    """
    Integrates a non-linear CC-CV charging curve (with cold-gate thermal derating)
    in 2% SOC steps. Returns (kwh, minutes, cost_inr, curve_points).
    """
    v = VEHICLES.get(vehicle_key, VEHICLES["nexon"])
    from_soc = max(0.0, min(99.0, float(from_soc)))
    to_soc = max(from_soc, min(100.0, float(to_soc)))
    usable_cap = v["usable_kwh"] * soh

    if to_soc <= from_soc:
        return 0.0, 0, 0, [{"soc": round(from_soc, 1), "min": 0.0, "kw": 0.0}]

    # Cold battery slows peak DC acceptance unless preconditioned with heat pump
    cold_derate = 1.0
    if temp_c < 15.0:
        penalty = (15.0 - temp_c) * (0.018 if v["heat_pump"] else 0.030)
        cold_derate = max(0.45, 1.0 - penalty)

    peak_kw = min(float(station_kw), float(v["max_dc_kw"])) * cold_derate
    grid_eff = 0.92  # charger AC/DC conversion efficiency

    step = 2.0
    cur = from_soc
    total_min = 0.0
    total_batt_kwh = 0.0
    curve = [{"soc": round(cur, 1), "min": 0.0, "kw": round(peak_kw * cc_cv_power_factor(cur, v["is_lfp"]), 1)}]

    while cur < to_soc - 1e-6:
        nxt = min(to_soc, cur + step)
        mid = 0.5 * (cur + nxt)
        kw = max(2.0, peak_kw * cc_cv_power_factor(mid, v["is_lfp"]))
        dkwh = (nxt - cur) / 100.0 * usable_cap
        dmin = (dkwh / kw) * 60.0
        total_batt_kwh += dkwh
        total_min += dmin
        cur = nxt
        curve.append({"soc": round(cur, 1), "min": round(total_min, 1), "kw": round(kw, 1)})

    billed_kwh = total_batt_kwh / grid_eff
    return round(billed_kwh, 1), int(round(total_min)), int(round(billed_kwh * price)), curve
