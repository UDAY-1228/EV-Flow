// EV Flow Cockpit JS — Stacking ML Inference, Physics Decomposition,
// Eco-Coach, Multi-Stop Routing, Demand Forecasting, Calibration & QR Booking

const $ = id => document.getElementById(id);
const STORAGE_KEY = "evflow_state_v2";

const S = {
  cfg: null,
  loc: [17.4800, 78.4200],
  data: null,
  station: null,
  slot: null,
  timer: null,
};

async function api(url, body, method) {
  const opt = body !== undefined || method
    ? {
        method: method || "POST",
        headers: { "Content-Type": "application/json" },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      }
    : {};
  const r = await fetch(url, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || "Request failed");
  return j;
}

const SLIDER_IDS = [
  "soc", "soh", "target_soc", "speed", "traffic", "temp",
  "wind_kmh", "grade_pct", "load", "tire_psi_delta",
];

function saveState() {
  try {
    const state = { ...params(), preset: $("preset").value, destPreset: $("destPreset").value };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (_) {}
}

function loadSavedState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function params() {
  const destName = $("destPreset") ? $("destPreset").value : "None (Local Radius)";
  const destCoords = S.cfg?.destinations?.[destName] || null;
  const p = {
    vehicle: $("vehicle").value,
    soc: +$("soc").value,
    soh: +$("soh").value,
    target_soc: +$("target_soc").value,
    speed: +$("speed").value,
    traffic: +$("traffic").value,
    temp: +$("temp").value,
    wind_kmh: +$("wind_kmh").value,
    grade_pct: +$("grade_pct").value,
    load: +$("load").value,
    tire_psi_delta: +$("tire_psi_delta").value,
    road: $("road").value,
    style: $("style").value,
    regen_level: +$("regen_level").value,
    ac: $("ac").checked,
    rain: $("rain").checked,
    trip_km: +$("trip_km").value || 0,
    lat: S.loc[0],
    lng: S.loc[1],
  };
  if (destCoords) {
    p.dest_lat = destCoords[0];
    p.dest_lng = destCoords[1];
  }
  return p;
}

// ---------- Tabs ----------
document.querySelectorAll(".tab").forEach(b => {
  b.onclick = () => showTab(b.dataset.tab);
});

function showTab(t) {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x.dataset.tab === t));
  document.querySelectorAll(".panel").forEach(x => x.classList.toggle("active", x.id === "tab-" + t));
  if (t === "calibrate") loadCalibration();
  if (t === "model") loadModel();
}

// ---------- Init ----------
async function init() {
  S.cfg = await api("/api/config");
  $("vehicle").innerHTML = Object.entries(S.cfg.vehicles)
    .map(([k, v]) => `<option value="${k}">${v.name} (${v.capacity_kwh} kWh · ${v.chemistry})</option>`)
    .join("");
  $("preset").innerHTML = Object.keys(S.cfg.locations)
    .map(k => `<option value="${k}">${k}</option>`)
    .join("");
  $("destPreset").innerHTML = Object.keys(S.cfg.destinations)
    .map(k => `<option value="${k}">${k}</option>`)
    .join("");

  const saved = loadSavedState();
  const query = new URLSearchParams(window.location.search);

  if (saved) {
    if (saved.vehicle && S.cfg.vehicles[saved.vehicle]) $("vehicle").value = saved.vehicle;
    SLIDER_IDS.forEach(id => {
      if (saved[id] !== undefined && $(id)) $(id).value = saved[id];
    });
    if (saved.road) $("road").value = saved.road;
    if (saved.style) $("style").value = saved.style;
    if (saved.regen_level !== undefined) $("regen_level").value = saved.regen_level;
    if (saved.ac !== undefined) $("ac").checked = saved.ac;
    if (saved.rain !== undefined) $("rain").checked = saved.rain;
    if (saved.trip_km) $("trip_km").value = saved.trip_km;
    if (saved.destPreset && S.cfg.destinations[saved.destPreset] !== undefined) {
      $("destPreset").value = saved.destPreset;
    }
  }

  const reqLoc = query.get("location");
  const initPreset = reqLoc && S.cfg.locations[reqLoc]
    ? reqLoc
    : (saved?.preset && S.cfg.locations[saved.preset] ? saved.preset : "Kukatpally");
  $("preset").value = initPreset;
  S.loc = reqLoc ? S.cfg.locations[initPreset] : (saved?.lat ? [saved.lat, saved.lng] : S.cfg.locations[initPreset]);

  SLIDER_IDS.forEach(id => {
    $(id + "V").textContent = $(id).value;
    $(id).oninput = () => {
      $(id + "V").textContent = $(id).value;
      schedule();
    };
  });

  $("preset").onchange = () => {
    S.loc = S.cfg.locations[$("preset").value];
    refresh();
  };
  ["vehicle", "road", "style", "regen_level", "ac", "rain", "trip_km", "destPreset"].forEach(id => {
    $(id).onchange = schedule;
  });
  $("trip_km").oninput = schedule;
  $("btnGps").onclick = useGps;
  $("btnWeather").onclick = liveWeather;
  $("btnLogTrip").onclick = submitCalibration;
  $("btnResetCal").onclick = resetCalibration;

  updateVehicleSpecs();
  $("vehicle").addEventListener("change", updateVehicleSpecs);

  await refresh();
  const stationId = query.get("station");
  if (stationId) await openBooking(stationId);
}

function updateVehicleSpecs() {
  const v = S.cfg?.vehicles?.[$("vehicle").value];
  if (!v) return;
  $("vehSpecs").innerHTML = `
    <span>${v.segment}</span>
    <span>Max DC ${v.max_dc_kw} kW</span>
    <span>CdA ${v.cd_a}</span>
    <span>${v.heat_pump ? "Heat Pump" : "PTC Heater"}</span>
  `;
}

function schedule() {
  clearTimeout(S.timer);
  S.timer = setTimeout(refresh, 220);
}

// ---------- Main Refresh ----------
async function refresh() {
  saveState();
  $("locInfo").textContent = `Origin: ${S.loc[0].toFixed(4)}, ${S.loc[1].toFixed(4)}`;
  try {
    S.data = await api("/api/analyze", params());
  } catch (e) {
    console.error(e);
    return;
  }
  renderRange(S.data);
  renderQuickStations(S.data);
}

// ---------- Range & Physics Tab ----------
function renderRange(d) {
  $("modelBadge").textContent = `Model: ${d.model_name}`;
  $("calBadge").textContent = `Driver Cal: ${d.calibration_factor}x (${d.calibration_trips} trips)`;
  if ($("calPredWh") && !$("calPredWh").value) {
    $("calPredWh").value = Math.round(d.consumption_wh_km);
  }

  $("gNum").textContent = Math.round(d.range_km);
  const maxKm = 550;
  $("gArc").style.strokeDashoffset = 502 * (1 - Math.min(d.range_km / maxKm, 1));
  $("gArc").style.stroke = d.range_km < 60 ? "#ef4444" : d.range_km < 130 ? "#f59e0b" : "#10b981";
  $("p10Km").textContent = Math.round(d.range_p10_km) + " km";
  $("safeKm").textContent = Math.round(d.safe_range_km) + " km";
  $("p90Km").textContent = Math.round(d.range_p90_km) + " km";
  $("whkm").textContent = d.consumption_wh_km;

  const mx = Math.max(d.static_range_km, d.range_km, 1) * 1.05;
  $("barStatic").style.width = (d.static_range_km / mx) * 100 + "%";
  $("barAI").style.width = (d.range_km / mx) * 100 + "%";
  $("valStatic").textContent = Math.round(d.static_range_km) + " km";
  $("valAI").textContent = Math.round(d.range_km) + " km";

  const diff = Math.round(d.static_range_km - d.range_km);
  $("cmpNote").textContent = diff > 0
    ? `A static dashboard would over-estimate range by ~${diff} km under these conditions.`
    : `Favorable driving conditions yield +${-diff} km over the rated baseline.`;

  const t = d.trip;
  $("tripBox").innerHTML = !t ? "" : t.confident_reachable
    ? `<div class="trip ok">Trip (${t.km} km) is confidently reachable even at conservative P10 bounds (+${t.margin_km} km margin).</div>`
    : t.reachable
      ? `<div class="trip warn">Trip (${t.km} km) is reachable at P50 (+${t.margin_km} km), but tight at P10 worst-case. Consider a short top-up.</div>`
      : `<div class="trip no">Short by ${Math.abs(t.margin_km)} km for ${t.km} km trip. Use a recommended charging stop below.</div>`;

  // Multi-Stop Route Plan
  const rp = d.route_plan;
  if (!rp) {
    $("routePlanBox").innerHTML = "";
  } else if (rp.direct_feasible) {
    $("routePlanBox").innerHTML = `<div class="trip ok">${rp.message}</div>`;
  } else if (rp.feasible && rp.stops.length) {
    $("routePlanBox").innerHTML = `
      <div class="route-box">
        <strong>Multi-Stop AI Route Plan</strong>
        <p class="small muted">${rp.message}</p>
        ${rp.stops.map((st, idx) => `
          <div class="route-stop">
            <span>Stop ${idx + 1}: <b>${st.name}</b> (${st.leg_km} km · arrive ${st.arrival_soc}% → ${st.charge_to_soc}%)</span>
            <button class="button small primary" style="width:auto" onclick="openBooking('${st.station_id}')">Book</button>
          </div>
        `).join("")}
      </div>`;
  } else {
    $("routePlanBox").innerHTML = `<div class="trip no">${rp.message}</div>`;
  }

  // Physics Energy Breakdown
  const pb = d.physics_breakdown;
  const components = [
    { label: "Aero Drag", val: pb.aero_wh_km, cls: "c-blue" },
    { label: "Rolling Resistance", val: pb.rolling_wh_km, cls: "c-teal" },
    { label: "Elevation Grade", val: pb.grade_wh_km, cls: pb.grade_wh_km >= 0 ? "c-amber" : "c-green" },
    { label: "Stop-Go Net", val: pb.traffic_net_wh_km, cls: "c-orange" },
    { label: "HVAC + Aux", val: pb.hvac_aux_wh_km, cls: "c-purple" },
    { label: "Thermal Battery", val: pb.thermal_loss_wh_km, cls: "c-red" },
    { label: "Regen Recovered", val: -pb.regen_recovered_wh_km, cls: "c-green" },
  ];
  const mxP = Math.max(...components.map(c => Math.abs(c.val)), 1);
  $("physicsBars").innerHTML = components.map(c => `
    <div class="imp">
      <span>${c.label}</span>
      <div class="bar"><i class="${c.cls}" style="width:${Math.min(100, Math.abs(c.val) / mxP * 100)}%"></i></div>
      <b>${c.val > 0 ? "+" : ""}${c.val} Wh</b>
    </div>
  `).join("");

  // AI Eco-Coach Recommendations
  $("ecoTips").innerHTML = d.eco_tips.map(tip => `
    <div class="eco-tip">
      <div>
        <strong>${tip.action}</strong>
        <span class="badge ${tip.gain_km > 0 ? "success" : "muted"}">${tip.gain_km > 0 ? `+${tip.gain_km} km` : "Optimal"}</span>
      </div>
      ${tip.gain_km > 0 ? `<button class="ghost small-btn" type="button" onclick="applyEcoTip('${tip.action.replace(/'/g, "")}')">Apply</button>` : ""}
    </div>
  `).join("");

  // Speed-vs-Range Curve
  drawSpeedCurve(d.speed_curve, +$("speed").value);

  // Counterfactual XAI Factor Impacts
  const mxI = Math.max(...d.impacts.map(i => i.km), 1);
  $("impacts").innerHTML = d.impacts.slice(0, 7).map(i => `
    <div class="imp">
      <span>${i.factor}</span>
      <div class="bar"><i style="width:${(i.km / mxI) * 100}%"></i></div>
      <b>${i.km > 0 ? "-" + i.km : "0"} km</b>
    </div>
  `).join("");
}

window.applyEcoTip = function (label) {
  if (label.includes("Eco")) $("style").value = "eco";
  if (label.includes("60 km/h")) { $("speed").value = 60; $("speedV").textContent = 60; }
  else if (label.includes("Reduce speed")) {
    const target = Math.max(45, +$("speed").value - 15);
    $("speed").value = target;
    $("speedV").textContent = target;
  }
  if (label.includes("Level 3")) $("regen_level").value = "3";
  if (label.includes("tires")) { $("tire_psi_delta").value = 0; $("tire_psi_deltaV").textContent = 0; }
  if (label.includes("HVAC")) $("ac").checked = false;
  refresh();
};

function drawSpeedCurve(curve, curSpeed) {
  const c = $("speedChart");
  if (!c || !curve?.length) return;
  const g = c.getContext("2d");
  const W = c.width, H = c.height, pad = 38;
  g.clearRect(0, 0, W, H);

  const minR = Math.min(...curve.map(x => x.range_km)) * 0.9;
  const maxR = Math.max(...curve.map(x => x.range_km)) * 1.06;
  const X = sp => pad + ((sp - 25) / 90) * (W - pad * 2);
  const Y = r => H - pad - ((r - minR) / Math.max(maxR - minR, 1)) * (H - pad * 2);

  g.strokeStyle = "#e2e8f0";
  g.fillStyle = "#64748b";
  g.font = "11px Inter, sans-serif";
  for (let i = 0; i <= 3; i++) {
    const val = minR + (maxR - minR) * (i / 3);
    const y = Y(val);
    g.beginPath(); g.moveTo(pad, y); g.lineTo(W - pad, y); g.stroke();
    g.fillText(Math.round(val) + "km", 2, y + 4);
  }
  curve.forEach(pt => {
    if (pt.speed % 20 === 5 || pt.speed === 45 || pt.speed === 85 || pt.speed === 115) {
      g.fillText(pt.speed, X(pt.speed) - 8, H - 10);
    }
  });

  // Curve line
  g.strokeStyle = "#0ea5a4";
  g.lineWidth = 3;
  g.beginPath();
  curve.forEach((pt, idx) => {
    if (idx === 0) g.moveTo(X(pt.speed), Y(pt.range_km));
    else g.lineTo(X(pt.speed), Y(pt.range_km));
  });
  g.stroke();

  // Best speed dot
  const best = curve.reduce((a, b) => (b.range_km > a.range_km ? b : a), curve[0]);
  g.fillStyle = "#10b981";
  g.beginPath(); g.arc(X(best.speed), Y(best.range_km), 5, 0, Math.PI * 2); g.fill();

  // Current speed marker
  const cx = X(Math.min(115, Math.max(25, curSpeed)));
  g.strokeStyle = "#ef4444";
  g.lineWidth = 1.5;
  g.setLineDash([4, 3]);
  g.beginPath(); g.moveTo(cx, pad / 2); g.lineTo(cx, H - pad); g.stroke();
  g.setLineDash([]);

  $("speedOptNote").textContent =
    `Peak efficiency at ~${best.speed} km/h (${best.range_km} km · ${best.wh_km} Wh/km). Red dashed line marks current speed.`;
}

// ---------- Quick Stations & Pre-Booking ----------
function renderQuickStations(d) {
  const box = $("quickStations");
  if (!box) return;
  const top = d.stations.slice(0, 6);
  box.innerHTML = top.map(s => `
    <div class="st ${!s.reachable ? "out" : ""} ${s.recommended ? "rec" : ""}">
      <div>
        <h4>${s.name} ${s.recommended ? '<span class="badge success">AI Pick</span>' : ""}
          ${!s.reachable ? '<span class="badge muted">Out of range</span>' : ""}</h4>
        <div class="meta">
          <span>${s.distance_km} km · ${s.eta_min} min</span>
          <span>Arrive ${Math.max(s.arrival_soc, 0).toFixed(0)}%</span>
          <span>${s.power_kw} kW</span>
          <span>${s.free_now}/${s.chargers} free (${s.demand_level} demand)</span>
          <span>Charge ${s.charge_min}m · ₹${s.cost}</span>
        </div>
      </div>
      <button class="prebook-button" type="button" ${s.reachable ? "" : "disabled"} onclick="openBooking('${s.id}')">Select</button>
    </div>
  `).join("");
}

window.openBooking = async function (id) {
  const s = S.data?.stations?.find(x => x.id === id);
  if (!s) return;
  S.station = s;
  S.slot = null;
  showTab("book");

  let res;
  try {
    res = await api(`/api/slots/${id}?eta=${s.eta_min}&temp=${$("temp").value}&rain=${$("rain").checked ? 1 : 0}`);
  } catch (err) {
    $("bkResult").innerHTML = `<div class="trip no">${err.message}</div>`;
    return;
  }

  $("bookEmpty").style.display = "none";
  $("bookArea").style.display = "block";
  $("bkTitle").textContent = `${s.name} (${s.operator || s.type})`;
  $("bkSub").textContent =
    `${s.distance_km} km · ETA ${s.eta_min} min · Arrive with ${Math.max(s.arrival_soc, 0).toFixed(1)}% SOC · ${s.power_kw} kW · ₹${s.price}/kWh`;
  $("bkResult").innerHTML = "";
  $("btnConfirm").disabled = true;
  $("bkSummary").textContent = "Select a feasible slot below to calculate your CC-CV charging session.";

  drawDemandChart(res.slots);
  drawChargeCurveChart(s.charge_curve || []);

  $("slotGrid").innerHTML = res.slots.map((sl, i) => {
    const cls = sl.free === 0 ? "full" : !sl.feasible ? "past" : "";
    const sub = sl.free === 0 ? `FULL (${sl.occupancy_pct}%)` : !sl.feasible ? "before arrival" : `${sl.free}/${sl.total} free · ${sl.demand_level}`;
    return `<div class="slot ${cls}" data-i="${i}"><b>${sl.label}</b>${sub}</div>`;
  }).join("");

  document.querySelectorAll(".slot").forEach(el => {
    if (el.classList.contains("full") || el.classList.contains("past")) return;
    el.onclick = () => {
      document.querySelectorAll(".slot").forEach(x => x.classList.remove("sel"));
      el.classList.add("sel");
      S.slot = res.slots[+el.dataset.i];
      $("btnConfirm").disabled = false;
      $("bkSummary").innerHTML =
        `<b>${S.slot.label}</b> at ${s.name}<br>Charge ${Math.max(s.arrival_soc, 0).toFixed(1)}% → ${$("target_soc").value}% · ` +
        `<b>${s.charge_kwh} kWh</b> · <b>~${s.charge_min} min</b> (CC-CV curve) · est. <b>₹${s.cost}</b>`;
    };
  });
  $("btnConfirm").onclick = confirmBooking;
};

function drawDemandChart(slots) {
  const c = $("demandChart");
  if (!c || !slots?.length) return;
  const g = c.getContext("2d");
  const W = c.width, H = c.height, pad = 28;
  g.clearRect(0, 0, W, H);
  const bw = (W - pad * 2) / slots.length;
  g.font = "10px Inter, sans-serif";
  slots.forEach((sl, i) => {
    const pct = sl.occupancy_pct / 100;
    const h = pct * (H - pad * 2);
    const x = pad + i * bw + 3;
    const y = H - pad - h;
    g.fillStyle = sl.occupancy_pct >= 72 ? "#ef4444" : sl.occupancy_pct >= 50 ? "#f59e0b" : "#10b981";
    g.fillRect(x, y, Math.max(8, bw - 6), h);
    g.fillStyle = "#64748b";
    if (i % 2 === 0) g.fillText(sl.hour_label, x, H - 8);
  });
  g.fillStyle = "#334155";
  g.fillText("Predicted Occupancy % (ML Forecaster)", pad, 14);
}

function drawChargeCurveChart(curve) {
  const c = $("chargeCurveChart");
  if (!c || !curve?.length) return;
  const g = c.getContext("2d");
  const W = c.width, H = c.height, pad = 34;
  g.clearRect(0, 0, W, H);
  const maxMin = Math.max(...curve.map(p => p.min), 10);
  const maxKw = Math.max(...curve.map(p => p.kw), 20);
  const X = m => pad + (m / maxMin) * (W - pad * 2);
  const Ysoc = soc => H - pad - (soc / 100) * (H - pad * 2);
  const Ykw = kw => H - pad - (kw / maxKw) * (H - pad * 2);

  g.strokeStyle = "#2563eb";
  g.lineWidth = 2.5;
  g.beginPath();
  curve.forEach((p, i) => (i === 0 ? g.moveTo(X(p.min), Ysoc(p.soc)) : g.lineTo(X(p.min), Ysoc(p.soc))));
  g.stroke();

  g.strokeStyle = "#f59e0b";
  g.lineWidth = 2;
  g.beginPath();
  curve.forEach((p, i) => (i === 0 ? g.moveTo(X(p.min), Ykw(p.kw)) : g.lineTo(X(p.min), Ykw(p.kw))));
  g.stroke();

  g.fillStyle = "#2563eb"; g.font = "11px Inter, sans-serif";
  g.fillText("SOC %", pad, 14);
  g.fillStyle = "#d97706";
  g.fillText(`Power kW (max ${Math.round(maxKw)} kW)`, pad + 65, 14);
  g.fillStyle = "#64748b";
  g.fillText(`0m`, pad, H - 8);
  g.fillText(`${Math.round(maxMin)}m`, W - pad - 18, H - 8);
}

async function confirmBooking() {
  const p = params();
  try {
    const r = await api("/api/book", {
      station_id: S.station.id,
      slot_start: S.slot.start,
      driver: $("bkName").value,
      plate: $("bkPlate").value,
      vehicle: p.vehicle,
      soh: p.soh,
      temp: p.temp,
      rain: p.rain,
      arrival_soc: Math.max(S.station.arrival_soc, 0),
      target_soc: p.target_soc,
    });
    $("bkResult").innerHTML = `
      <div class="ticket qr-ticket">
        <div>
          <div class="muted small">CONFIRMED DIGITAL PASS</div>
          <div class="code">${r.code}</div>
          <div><b>${r.station}</b><br>${r.slot}<br>${r.kwh} kWh · ~${r.minutes} min · ~₹${r.cost}</div>
          <a class="button small primary" style="width:auto;margin-top:10px" href="/bookings-page">View All QR Passes</a>
        </div>
        <img src="${r.qr_url}" alt="QR Pass ${r.code}" class="qr-img">
      </div>`;
    $("btnConfirm").disabled = true;
    refresh();
  } catch (e) {
    $("bkResult").innerHTML = `<div class="trip no">${e.message}</div>`;
  }
}

// ---------- GPS & Live Weather ----------
function useGps() {
  if (!navigator.geolocation) return alert("GPS not supported in this browser.");
  navigator.geolocation.getCurrentPosition(
    p => { S.loc = [p.coords.latitude, p.coords.longitude]; refresh(); },
    () => alert("Could not get GPS location. Pick a preset or use the Stations map.")
  );
}

async function liveWeather() {
  try {
    const w = await api(`/api/environment?lat=${S.loc[0]}&lng=${S.loc[1]}`);
    $("temp").value = Math.round(Math.min(46, Math.max(-2, w.temp_c)));
    $("tempV").textContent = $("temp").value;
    $("wind_kmh").value = Math.round(Math.min(40, Math.max(-35, w.wind_kmh * 0.4)));
    $("wind_kmhV").textContent = $("wind_kmh").value;
    $("rain").checked = w.rain;
    refresh();
    alert(`Live weather synced: ${w.temp_c} °C, wind ${w.wind_kmh} km/h, rain: ${w.rain ? "Yes" : "No"}`);
  } catch (e) {
    alert("Could not reach Open-Meteo live weather (offline mode active).");
  }
}

// ---------- Driver Calibration ----------
async function loadCalibration() {
  const res = await api("/api/calibrate");
  $("calBadge").textContent = `Driver Cal: ${res.factor}x (${res.trips} trips)`;
  const box = $("calLogs");
  if (!res.logs.length) {
    box.innerHTML = `<p class="muted">No trips logged yet. Calibration is neutral (1.000x).</p>`;
    return;
  }
  box.innerHTML = `<table class="data-table"><thead><tr><th>Vehicle</th><th>Pred</th><th>Actual</th><th>Ratio</th><th>Dist</th></tr></thead><tbody>` +
    res.logs.map(l => `<tr><td>${l.vehicle}</td><td>${l.predicted_wh_km}</td><td>${l.actual_wh_km}</td><td><b>${l.ratio.toFixed(2)}x</b></td><td>${l.distance_km} km</td></tr>`).join("") +
    `</tbody></table>`;
}

async function submitCalibration() {
  const pred = +$("calPredWh").value || S.data?.consumption_wh_km || 160;
  const actual = +$("calActualWh").value;
  const dist = +$("calDist").value || 25;
  if (!actual || actual < 60) return alert("Enter an observed actual Wh/km (>= 60).");
  await api("/api/calibrate", {
    vehicle: $("vehicle").value,
    predicted_wh_km: pred,
    actual_wh_km: actual,
    distance_km: dist,
    temp: +$("temp").value,
    style: $("style").value,
  });
  await loadCalibration();
  await refresh();
}

async function resetCalibration() {
  await api("/api/calibrate", undefined, "DELETE");
  await loadCalibration();
  await refresh();
}

// ---------- Model Summary Tab ----------
async function loadModel() {
  const m = await api("/api/metrics");
  $("modelTable").innerHTML = `<table class="data-table"><thead><tr><th>Model</th><th>R²</th><th>MAE (Wh/km)</th><th>Range MAE</th><th>MAPE</th></tr></thead><tbody>` +
    m.models.map(x => `<tr class="${x.model === m.best_model ? "highlight" : ""}"><td>${x.model}${x.model === m.best_model ? " (best)" : ""}</td><td>${x.r2}</td><td>${x.mae_wh_km}</td><td>${x.range_mae_km} km</td><td>${x.range_mape_pct}%</td></tr>`).join("") +
    `<tr><td>Static Rated Baseline</td><td>–</td><td>–</td><td>${m.baseline_static.range_mae_km} km</td><td>${m.baseline_static.range_mape_pct}%</td></tr></tbody></table>`;
  $("dsInfo").textContent =
    `Dataset: ${m.dataset.rows} rows · ${m.dataset.features.length} features · 5-Fold CV R² = ${m.cv_r2_mean} ± ${m.cv_r2_std} · P10–P90 Coverage = ${m.quantile_coverage_pct}%`;

  const mx = m.importances[0]?.importance || 1;
  $("featImp").innerHTML = m.importances.slice(0, 8).map(f =>
    `<div class="fi"><span>${f.feature}</span><div class="bar"><i style="width:${(f.importance / mx) * 100}%"></i></div><b>${(f.importance * 100).toFixed(1)}%</b></div>`
  ).join("");
  drawScatter(m.scatter);
}

function drawScatter(pts) {
  const c = $("scatter");
  if (!c || !pts?.length) return;
  const g = c.getContext("2d"), W = c.width, H = c.height, pad = 38;
  g.clearRect(0, 0, W, H);
  const mx = Math.max(...pts.map(p => Math.max(p[0], p[1]))) * 1.05;
  const X = v => pad + (v / mx) * (W - pad * 2);
  const Y = v => H - pad - (v / mx) * (H - pad * 2);
  g.strokeStyle = "#cbd5e1"; g.fillStyle = "#64748b"; g.font = "11px Inter, sans-serif";
  for (let t = 0; t <= mx; t += 100) {
    g.beginPath(); g.moveTo(X(t), pad / 2); g.lineTo(X(t), H - pad); g.stroke();
    g.fillText(t, X(t) - 8, H - pad + 14);
    g.beginPath(); g.moveTo(pad, Y(t)); g.lineTo(W - pad / 2, Y(t)); g.stroke();
    g.fillText(t, 6, Y(t) + 4);
  }
  g.strokeStyle = "#ef4444"; g.setLineDash([5, 4]);
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(mx), Y(mx)); g.stroke();
  g.setLineDash([]);
  g.fillStyle = "rgba(14, 165, 164, 0.65)";
  pts.forEach(p => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 3, 0, Math.PI * 2); g.fill(); });
}

init();
