"""
ev_core.py - Modern EV Physics, 400V/800V Telemetry & Charging Curve Engine
EV Flow: Advanced ML Range Predictor & Intelligent Charging Platform

Contains:
  1. 14 Modern EV presets (400V & 800V, LFP/NMC/Blade, V2L, Heat Pump) + Custom EV support
  2. Longitudinal vehicle dynamics + battery electro-thermal & preconditioning model
  3. Synthetic telemetry & station-demand dataset generators
  4. Physics-aware feature engineering (34 features for range, 10 for demand)
  5. Non-linear CC-CV fast charging taper, 10-80% window optimizer, & battery longevity advisor
"""
import math
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. MODERN EV FLEET SPECIFICATIONS (2024-2026 MODELS + CUSTOM SUPPORT)
# ----------------------------------------------------------------------------
VEHICLES = {
    "nexon": {
        "name": "Tata Nexon EV 45",
        "segment": "Compact SUV",
        "capacity_kwh": 45.0,
        "usable_kwh": 43.2,
        "base_wh_km": 148,
        "max_dc_kw": 60,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1400,
        "cd_a": 0.785,
        "crr": 0.0095,
        "drivetrain_eff": 0.90,
        "regen_eff": 0.68,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "supports_precond": 0,
        "v2l_max_kw": 3.3,
        "rated_km": 350,
    },
    "tiago": {
        "name": "Tata Tiago EV LR",
        "segment": "City Hatch",
        "capacity_kwh": 24.0,
        "usable_kwh": 23.0,
        "base_wh_km": 122,
        "max_dc_kw": 25,
        "architecture_v": 320,
        "connector": "CCS2",
        "mass_kg": 1180,
        "cd_a": 0.731,
        "crr": 0.0095,
        "drivetrain_eff": 0.89,
        "regen_eff": 0.62,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "supports_precond": 0,
        "v2l_max_kw": 0.0,
        "rated_km": 250,
    },
    "punch": {
        "name": "Tata Punch EV LR",
        "segment": "Micro SUV",
        "capacity_kwh": 35.0,
        "usable_kwh": 33.6,
        "base_wh_km": 132,
        "max_dc_kw": 50,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1320,
        "cd_a": 0.775,
        "crr": 0.0095,
        "drivetrain_eff": 0.90,
        "regen_eff": 0.65,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "supports_precond": 0,
        "v2l_max_kw": 0.0,
        "rated_km": 315,
    },
    "windsor": {
        "name": "MG Windsor EV Pro",
        "segment": "CUV",
        "capacity_kwh": 52.9,
        "usable_kwh": 50.5,
        "base_wh_km": 146,
        "max_dc_kw": 60,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1560,
        "cd_a": 0.760,
        "crr": 0.0092,
        "drivetrain_eff": 0.91,
        "regen_eff": 0.70,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 0,
        "supports_precond": 0,
        "v2l_max_kw": 3.3,
        "rated_km": 449,
    },
    "zs": {
        "name": "MG ZS EV",
        "segment": "Mid SUV",
        "capacity_kwh": 50.3,
        "usable_kwh": 48.3,
        "base_wh_km": 164,
        "max_dc_kw": 76,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1610,
        "cd_a": 0.787,
        "crr": 0.0092,
        "drivetrain_eff": 0.91,
        "regen_eff": 0.70,
        "chemistry": "NMC",
        "is_lfp": 0,
        "heat_pump": 0,
        "supports_precond": 1,
        "v2l_max_kw": 2.2,
        "rated_km": 390,
    },
    "xuv400": {
        "name": "Mahindra XUV400 Pro",
        "segment": "Compact SUV",
        "capacity_kwh": 39.4,
        "usable_kwh": 37.8,
        "base_wh_km": 158,
        "max_dc_kw": 50,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1580,
        "cd_a": 0.854,
        "crr": 0.0098,
        "drivetrain_eff": 0.89,
        "regen_eff": 0.65,
        "chemistry": "NMC",
        "is_lfp": 0,
        "heat_pump": 0,
        "supports_precond": 0,
        "v2l_max_kw": 0.0,
        "rated_km": 310,
    },
    "creta_ev": {
        "name": "Hyundai Creta Electric LR",
        "segment": "Mid SUV",
        "capacity_kwh": 51.4,
        "usable_kwh": 49.0,
        "base_wh_km": 145,
        "max_dc_kw": 100,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1540,
        "cd_a": 0.748,
        "crr": 0.0089,
        "drivetrain_eff": 0.92,
        "regen_eff": 0.74,
        "chemistry": "NMC",
        "is_lfp": 0,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.6,
        "rated_km": 420,
    },
    "be6": {
        "name": "Mahindra BE 6 (79 kWh)",
        "segment": "Born-EV SUV",
        "capacity_kwh": 79.0,
        "usable_kwh": 76.0,
        "base_wh_km": 152,
        "max_dc_kw": 175,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1950,
        "cd_a": 0.675,
        "crr": 0.0086,
        "drivetrain_eff": 0.93,
        "regen_eff": 0.76,
        "chemistry": "LFP Blade",
        "is_lfp": 1,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.3,
        "rated_km": 550,
    },
    "xev9e": {
        "name": "Mahindra XEV 9e (79 kWh)",
        "segment": "Coupe SUV",
        "capacity_kwh": 79.0,
        "usable_kwh": 76.0,
        "base_wh_km": 156,
        "max_dc_kw": 175,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 2020,
        "cd_a": 0.695,
        "crr": 0.0087,
        "drivetrain_eff": 0.93,
        "regen_eff": 0.76,
        "chemistry": "LFP Blade",
        "is_lfp": 1,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.3,
        "rated_km": 535,
    },
    "harrier_ev": {
        "name": "Tata Harrier.ev AWD",
        "segment": "Flagship SUV",
        "capacity_kwh": 75.0,
        "usable_kwh": 72.0,
        "base_wh_km": 174,
        "max_dc_kw": 120,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 2120,
        "cd_a": 0.810,
        "crr": 0.0092,
        "drivetrain_eff": 0.91,
        "regen_eff": 0.74,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.3,
        "rated_km": 480,
    },
    "byd_atto3": {
        "name": "BYD Atto 3",
        "segment": "Crossover SUV",
        "capacity_kwh": 60.5,
        "usable_kwh": 58.1,
        "base_wh_km": 155,
        "max_dc_kw": 88,
        "architecture_v": 400,
        "connector": "CCS2",
        "mass_kg": 1750,
        "cd_a": 0.719,
        "crr": 0.0088,
        "drivetrain_eff": 0.92,
        "regen_eff": 0.74,
        "chemistry": "LFP Blade",
        "is_lfp": 1,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.3,
        "rated_km": 460,
    },
    "ioniq5": {
        "name": "Hyundai Ioniq 5 RWD",
        "segment": "800V E-GMP",
        "capacity_kwh": 72.6,
        "usable_kwh": 69.7,
        "base_wh_km": 162,
        "max_dc_kw": 220,
        "architecture_v": 800,
        "connector": "CCS2",
        "mass_kg": 1985,
        "cd_a": 0.743,
        "crr": 0.0085,
        "drivetrain_eff": 0.93,
        "regen_eff": 0.78,
        "chemistry": "NMC 800V",
        "is_lfp": 0,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.6,
        "rated_km": 520,
    },
    "ev6": {
        "name": "Kia EV6 GT-Line (800V)",
        "segment": "800V Sport",
        "capacity_kwh": 84.0,
        "usable_kwh": 80.0,
        "base_wh_km": 165,
        "max_dc_kw": 240,
        "architecture_v": 800,
        "connector": "CCS2",
        "mass_kg": 2060,
        "cd_a": 0.715,
        "crr": 0.0085,
        "drivetrain_eff": 0.94,
        "regen_eff": 0.79,
        "chemistry": "NMC 800V",
        "is_lfp": 0,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 3.6,
        "rated_km": 580,
    },
    "model3": {
        "name": "Tesla Model 3 RWD",
        "segment": "Aero Sedan",
        "capacity_kwh": 60.0,
        "usable_kwh": 57.5,
        "base_wh_km": 134,
        "max_dc_kw": 170,
        "architecture_v": 400,
        "connector": "CCS2 / NACS",
        "mass_kg": 1765,
        "cd_a": 0.486,
        "crr": 0.0080,
        "drivetrain_eff": 0.94,
        "regen_eff": 0.80,
        "chemistry": "LFP",
        "is_lfp": 1,
        "heat_pump": 1,
        "supports_precond": 1,
        "v2l_max_kw": 0.0,
        "rated_km": 513,
    },
}

ROADS = ["city", "highway", "hilly"]
STYLES = ["eco", "normal", "aggressive"]

FEATURES = [
    # Vehicle & battery architecture
    "soc", "capacity_kwh", "usable_kwh", "base_wh_km", "soh",
    "mass_kg", "cd_a", "heat_pump", "is_lfp", "arch_800v",
    # Kinematics & modern EV controls
    "avg_speed", "traffic", "regen_level", "load_kg", "tire_psi_delta",
    "preconditioning", "v2l_kw",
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


def resolve_vehicle(p):
    """Returns vehicle spec dict, applying optional custom EV overrides."""
    vkey = p.get("vehicle", "nexon")
    if vkey not in VEHICLES:
        vkey = "nexon"
    v = dict(VEHICLES[vkey])
    if p.get("custom_ev"):
        c = p["custom_ev"]
        cap = max(15.0, min(150.0, float(c.get("capacity_kwh", v["capacity_kwh"]))))
        v["name"] = str(c.get("name") or "Custom Modern EV")[:40]
        v["capacity_kwh"] = cap
        v["usable_kwh"] = round(cap * 0.96, 1)
        v["base_wh_km"] = max(95.0, min(280.0, float(c.get("base_wh_km", v["base_wh_km"]))))
        v["max_dc_kw"] = max(15.0, min(350.0, float(c.get("max_dc_kw", v["max_dc_kw"]))))
        v["architecture_v"] = int(c.get("architecture_v", v["architecture_v"]))
        v["heat_pump"] = int(bool(c.get("heat_pump", v["heat_pump"])))
        v["is_lfp"] = int(bool(c.get("is_lfp", v["is_lfp"])))
        v["chemistry"] = "LFP (Custom)" if v["is_lfp"] else "NMC (Custom)"
        v["mass_kg"] = max(1000.0, min(3200.0, float(c.get("mass_kg", v["mass_kg"]))))
        v["cd_a"] = max(0.42, min(1.20, float(c.get("cd_a", v["cd_a"]))))
    return vkey, v


# ----------------------------------------------------------------------------
# 2. LONGITUDINAL VEHICLE DYNAMICS + ELECTRO-THERMAL & PRECONDITIONING MODEL
# ----------------------------------------------------------------------------
def physics_consumption_breakdown(
    soc, soh, capacity_kwh, base_wh_km, mass_kg, cd_a, crr, drivetrain_eff,
    regen_eff, heat_pump, is_lfp, arch_800v, avg_speed, traffic, temp_c, rain,
    wind_kmh, grade_pct, load_kg, tire_psi_delta, regen_level, ac_on, aux_kw,
    preconditioning, v2l_kw, road, style
):
    """
    Computes physically grounded energy consumption (Wh/km) including 800V efficiency,
    battery preconditioning thermal draw, and active V2L / ADAS auxiliary load.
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
    v2l_a = np.asarray(v2l_kw, dtype=float)
    precond_a = np.asarray(preconditioning, dtype=float)
    hp = np.asarray(heat_pump, dtype=float)
    lfp = np.asarray(is_lfp, dtype=float)
    is_800v = np.asarray(arch_800v, dtype=float) >= 700.0
    # 800V inverters reduce I^2R drivetrain losses slightly at high load
    eff = np.minimum(0.96, np.asarray(drivetrain_eff, dtype=float) + np.where(is_800v, 0.01, 0.0))
    r_eff_base = np.asarray(regen_eff, dtype=float)

    road_arr = np.asarray(road)
    style_arr = np.asarray(style)

    air_rho = 1.225 * (288.15 / np.maximum(temp + 273.15, 240.0))
    aero_wh = (0.5 * air_rho * np.asarray(cd_a, dtype=float) * (v_air ** 2)) / (3.6 * eff)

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

    soc_regen_cap = np.where(soc_a > 92.0, np.maximum(0.25, 1.0 - (soc_a - 92.0) * 0.08), 1.0)
    cold_regen_cap = np.where(temp < 10.0, np.maximum(0.45, 1.0 - (10.0 - temp) * 0.03), 1.0)
    style_regen_bonus = np.select([style_arr == "eco", style_arr == "aggressive"], [1.06, 0.85], 1.0)
    regen_actual = np.clip(
        r_eff_base * (0.20 + 0.267 * regen_lvl) * soc_regen_cap * cold_regen_cap * style_regen_bonus,
        0.0, 0.85,
    )

    grade_force_wh = (total_mass * g * np.sin(theta)) / 3.6
    grade_wh = np.where(grade >= 0.0, grade_force_wh / eff, grade_force_wh * regen_actual)
    hilly_undulation_wh = np.where(
        road_arr == "hilly",
        0.07 * (total_mass * g * 0.045 / 3.6) * (1.0 - regen_actual * eff),
        0.0,
    )
    grade_wh = grade_wh + hilly_undulation_wh

    style_accel = np.select([style_arr == "eco", style_arr == "aggressive"], [0.76, 1.42], 1.0)
    road_stops = np.select([road_arr == "city", road_arr == "hilly"], [1.25, 0.95], 0.35)
    gross_accel_wh = (total_mass / 1500.0) * (14.0 + 34.0 * traffic_a) * road_stops * style_accel / eff
    regen_recovered_wh = gross_accel_wh * 0.58 * regen_actual
    traffic_net_wh = gross_accel_wh - regen_recovered_wh

    cold_delta = np.maximum(0.0, 20.0 - temp)
    hot_delta = np.maximum(0.0, temp - 34.0)
    lfp_cold_mult = np.where(lfp > 0.5, 1.25, 1.0)
    soh_penalty = 1.0 + 0.35 * (1.0 - soh_a)
    base_traction = np.maximum(aero_wh + roll_wh + traffic_net_wh, 40.0)
    thermal_mult = (0.0085 * cold_delta * lfp_cold_mult + 0.0035 * hot_delta) * soh_penalty
    thermal_loss_wh = base_traction * thermal_mult

    cool_kw = np.maximum(0.0, temp - 23.0) * 0.145
    heat_kw_ptc = np.maximum(0.0, 19.0 - temp) * 0.24
    heat_kw = np.where(hp > 0.5, heat_kw_ptc * 0.45, heat_kw_ptc)
    hvac_kw = np.minimum(4.2, ac_a * (0.35 + cool_kw + heat_kw))

    # En-route DC fast-charge battery preconditioning (~1.8-3.0 kW thermal conditioning in cold)
    precond_kw = precond_a * np.where(temp < 20.0, np.minimum(3.0, 0.8 + 0.12 * (20.0 - temp)), 0.4)
    hvac_aux_wh = (hvac_kw + aux_a + v2l_a + precond_kw) * 1000.0 / speed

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


# ----------------------------------------------------------------------------
# 3. SYNTHETIC TELEMETRY & STATION DEMAND DATASET GENERATORS
# ----------------------------------------------------------------------------
def generate_dataset(n=18000, seed=42):
    """Generates physics-grounded modern EV trip telemetry rows."""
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
    arch_800v = np.array([1 if VEHICLES[k]["architecture_v"] >= 700 else 0 for k in vkey])

    soc = rng.uniform(8, 100, n)
    soh = rng.uniform(0.78, 1.0, n)
    road = rng.choice(ROADS, n, p=[0.48, 0.35, 0.17])
    traffic = np.clip(rng.beta(2, 3, n), 0, 1)
    base_sp = np.select([road == "city", road == "highway"], [44, 94], 54)
    speed = np.clip(base_sp - 30 * traffic + rng.normal(0, 7, n), 12, 128)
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
    tire_psi_delta = np.clip(rng.normal(-1.0, 2.4, n), -10, 4)
    regen_level = rng.choice([0, 1, 2, 3], n, p=[0.05, 0.20, 0.45, 0.30])
    ac_on = (rng.random(n) < np.where((temp > 26) | (temp < 15), 0.84, 0.32)).astype(int)
    aux_kw = np.clip(rng.normal(0.48, 0.18, n), 0.2, 1.4)
    preconditioning = (rng.random(n) < np.where(temp < 16, 0.35, 0.10)).astype(int)
    v2l_kw = np.where(rng.random(n) < 0.14, rng.uniform(0.3, 2.5, n), 0.0)

    wh = physics_consumption_breakdown(
        soc, soh, cap, base, mass, cd_a, crr, drv_eff, reg_eff, hp, is_lfp,
        arch_800v * 800, speed, traffic, temp, rain, wind_kmh, grade_pct,
        load, tire_psi_delta, regen_level, ac_on, aux_kw, preconditioning,
        v2l_kw, road, style
    )["total_wh_km"]
    wh = np.maximum(wh * rng.lognormal(0, 0.032, n), 60.0)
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
        "arch_800v": arch_800v,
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
        "preconditioning": preconditioning,
        "v2l_kw": v2l_kw.round(2),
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
        "mass_kg", "cd_a", "heat_pump", "is_lfp", "arch_800v",
        "avg_speed", "traffic", "regen_level", "load_kg", "tire_psi_delta",
        "preconditioning", "v2l_kw", "temp_c", "rain", "wind_kmh",
        "grade_pct", "ac_on", "aux_kw",
    ]
    for c in numeric_cols:
        X[c] = df[c].astype(float)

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
    vkey, v = resolve_vehicle(p)
    soh_raw = float(p.get("soh", 95))
    soh = soh_raw / 100.0 if soh_raw > 1.5 else soh_raw
    traffic_raw = float(p.get("traffic", 40))
    traffic = traffic_raw / 100.0 if traffic_raw > 1.0 else traffic_raw
    parked_hrs = max(0.0, min(48.0, float(p.get("parked_hours", 0))))
    sentry_on = bool(p.get("sentry_mode", False))
    # Sentry / standby parasitic drain reduces departure SOC before driving (~0.35% / hr)
    effective_soc = float(p.get("soc", 80)) - (parked_hrs * (0.35 if sentry_on else 0.04))
    effective_soc = float(np.clip(effective_soc, 1.0, 100.0))

    row = {
        "vehicle": vkey,
        "soc": effective_soc,
        "capacity_kwh": v["capacity_kwh"],
        "usable_kwh": v["usable_kwh"],
        "base_wh_km": v["base_wh_km"],
        "soh": float(np.clip(soh, 0.5, 1.0)),
        "mass_kg": v["mass_kg"],
        "cd_a": v["cd_a"],
        "heat_pump": v["heat_pump"],
        "is_lfp": v["is_lfp"],
        "arch_800v": 1 if v["architecture_v"] >= 700 else 0,
        "avg_speed": float(p.get("speed", 55)),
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
        "preconditioning": int(bool(p.get("preconditioning", False))),
        "v2l_kw": float(np.clip(float(p.get("v2l_kw", 0)), 0.0, 3.6)),
        "ac_on": int(bool(p.get("ac", True))),
        "aux_kw": float(p.get("aux_kw", 0.48)) + (0.25 if sentry_on else 0.0),
    }
    return pd.DataFrame([row])


# ----------------------------------------------------------------------------
# 5. GEOSPATIAL, CC-CV CHARGING CURVE & MODERN BATTERY HEALTH ADVISOR
# ----------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def cc_cv_power_factor(soc_pct, is_lfp=1, is_800v=False):
    """Piecewise CC-CV charging power taper curve (800V holds peak plateau longer)."""
    plateau_end = 60 if is_800v else 50
    if soc_pct < plateau_end:
        return 1.0
    if soc_pct < 78:
        drop = 0.18 if is_800v else (0.22 if is_lfp else 0.28)
        return 1.0 - (soc_pct - plateau_end) / (78.0 - plateau_end) * drop
    if soc_pct < 90:
        base = 0.82 if is_800v else (0.78 if is_lfp else 0.72)
        return base - (soc_pct - 78) / 12.0 * 0.36
    return max(0.14, 0.36 - (soc_pct - 90) / 10.0 * 0.22)


def charge_estimate(vehicle_key, station_kw, from_soc, to_soc, soh, price,
                    temp_c=28.0, preconditioning=False, custom_ev=None):
    """
    Integrates a non-linear CC-CV charging curve (with 800V plateau & cold-gate
    preconditioning boost) in 2% SOC steps.
    """
    _, v = resolve_vehicle({"vehicle": vehicle_key, "custom_ev": custom_ev})
    from_soc = max(0.0, min(99.0, float(from_soc)))
    to_soc = max(from_soc, min(100.0, float(to_soc)))
    usable_cap = v["usable_kwh"] * soh
    is_800v = v["architecture_v"] >= 700

    if to_soc <= from_soc:
        return 0.0, 0, 0, [{"soc": round(from_soc, 1), "min": 0.0, "kw": 0.0}]

    cold_derate = 1.0
    if temp_c < 16.0:
        penalty = (16.0 - temp_c) * (0.016 if v["heat_pump"] else 0.028)
        if preconditioning:
            penalty *= 0.22  # Preconditioning warms battery to optimal ~22C
        cold_derate = max(0.45, 1.0 - penalty)

    # 400V vehicles on 800V stalls still cap at max_dc_kw; 800V EVs unlock full high-power stalls
    peak_kw = min(float(station_kw), float(v["max_dc_kw"])) * cold_derate
    grid_eff = 0.93 if is_800v else 0.92

    step = 2.0
    cur = from_soc
    total_min = 0.0
    total_batt_kwh = 0.0
    curve = [{"soc": round(cur, 1), "min": 0.0, "kw": round(peak_kw * cc_cv_power_factor(cur, v["is_lfp"], is_800v), 1)}]

    while cur < to_soc - 1e-6:
        nxt = min(to_soc, cur + step)
        mid = 0.5 * (cur + nxt)
        kw = max(2.0, peak_kw * cc_cv_power_factor(mid, v["is_lfp"], is_800v))
        dkwh = (nxt - cur) / 100.0 * usable_cap
        dmin = (dkwh / kw) * 60.0
        total_batt_kwh += dkwh
        total_min += dmin
        cur = nxt
        curve.append({"soc": round(cur, 1), "min": round(total_min, 1), "kw": round(kw, 1)})

    billed_kwh = total_batt_kwh / grid_eff
    return round(billed_kwh, 1), int(round(total_min)), int(round(billed_kwh * price)), curve


def battery_longevity_advice(v, soh, target_soc, temp_c):
    """Generates chemistry-specific health & charging guidance for modern EVs."""
    is_lfp = bool(v["is_lfp"])
    tips = []
    if is_lfp:
        tips.append("LFP chemistry tolerates regular 100% charges; charge to 100% weekly for BMS calibration.")
    else:
        if target_soc > 85:
            tips.append("NMC battery longevity tip: cap daily charging at 80% unless departing immediately on a highway trip.")
        else:
            tips.append("NMC 20–80% daily window preserves cycle life (>2,000 cycles).")
    if temp_c < 15:
        tips.append("Cold ambient (<15°C): navigate via built-in charger routing or enable Preconditioning to avoid cold-gating.")
    elif temp_c > 38:
        tips.append("High heat (>38°C): park in shade and prefer 50–80% DC bursts to reduce thermal stress.")
    if soh < 0.88:
        tips.append(f"SOH at {round(soh*100,1)}%: reduce frequent >2C DC fast-charging when AC Level 2 is available.")
    return {
        "chemistry": v["chemistry"],
        "architecture": f"{v['architecture_v']}V",
        "daily_limit_rec": 100 if is_lfp else 80,
        "tips": tips,
    }
