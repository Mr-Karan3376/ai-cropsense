const I18N = {
  en: { title: "AI CropSense", sub: "Satellite-Based AI-Driven Smart Agriculture & Irrigation System" },
  te: { title: "AI క్రాప్‌సెన్స్", sub: "శాటిలైట్ ఆధారిత స్మార్ట్ వ్యవసాయం & నీటిపారుదల ప్లానర్" },
  hi: { title: "AI क्रॉपसेंस", sub: "सैटेलाइट आधारित स्मार्ट कृषि और सिंचाई योजनाकार" },
};

let currentLang = "en";
let map = null;
let tileLayer = null;
let farmsCache = [];
let activeLayer = "satellite";
let tileErrs = 0;
let ndviChart = null;
let lastAdviceText = "";
const chatHistory = [];

function esc(s) { return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

function speakOut(text) {
  if (!("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 0.94;
    window.speechSynthesis.speak(u);
  } catch (_) {}
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const txt = await res.text();
  let data = {};
  try { data = JSON.parse(txt); } catch (_) { data = { error: txt }; }
  if (!res.ok) throw new Error(data.error || `Error ${res.status}`);
  return data;
}

const TILES = {
  satellite: { url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr: "Tiles &copy; Esri World Imagery", label: "Esri Satellite" },
  osm: { url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", attr: "&copy; OpenStreetMap contributors", label: "OSM Street" },
};

function ndviColor(ndvi) {
  if (ndvi >= 0.65) return "#22c55e";
  if (ndvi >= 0.45) return "#38bdf8";
  if (ndvi >= 0.30) return "#f59e0b";
  return "#ef4444";
}

function setMapBadge(t) { document.getElementById("map-badge").textContent = t; }

/* ---------- Built-in Offline Telangana/AP Farm Geo-Canvas ---------- */
const FARM_BOUNDS = { minLat: 15.8, maxLat: 20.2, minLng: 77.5, maxLng: 82.4 };
let offlinePts = [];

function projFarm(lat, lng, w, h) {
  const pad = 28;
  const x = pad + ((lng - FARM_BOUNDS.minLng) / (FARM_BOUNDS.maxLng - FARM_BOUNDS.minLng)) * (w - pad * 2);
  const y = h - pad - ((lat - FARM_BOUNDS.minLat) / (FARM_BOUNDS.maxLat - FARM_BOUNDS.minLat)) * (h - pad * 2);
  return [x, y];
}

function drawOfflineFarmCanvas() {
  const canvas = document.getElementById("offline-farm-canvas");
  if (!canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(340, Math.floor(rect.width));
  const h = Math.max(340, Math.floor(rect.height));
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#0b1913";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(74, 222, 128, 0.14)";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "rgba(187, 247, 208, 0.65)";
  for (let lat = 16; lat <= 20; lat++) {
    const [, y] = projFarm(lat, FARM_BOUNDS.minLng, w, h);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    ctx.fillText(`${lat}°N`, 6, y - 3);
  }
  for (let lng = 78; lng <= 82; lng++) {
    const [x] = projFarm(FARM_BOUNDS.minLat, lng, w, h);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillText(`${lng}°E`, x + 3, 14);
  }

  offlinePts = [];
  farmsCache.forEach((f) => {
    const [x, y] = projFarm(f.lat, f.lng, w, h);
    const col = ndviColor(f.ndvi);
    ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(f.district, x + 12, y + 4);
    offlinePts.push({ x, y, r: 12, farm: f });
  });
}

function showOfflineMap(label) {
  activeLayer = "offline";
  document.getElementById("map-layer").value = "offline";
  document.getElementById("offline-farm-wrap").classList.add("active");
  setMapBadge(label || "Map: Offline Geo-Canvas");
  drawOfflineFarmCanvas();
}

function applyMapLayer(mode) {
  if (mode === "offline" || typeof L === "undefined" || !map) {
    showOfflineMap(typeof L === "undefined" ? "Map: Offline (CDN Blocked)" : "Map: Offline Geo-Canvas");
    return;
  }
  document.getElementById("offline-farm-wrap").classList.remove("active");
  activeLayer = mode;
  tileErrs = 0;
  if (tileLayer) { map.removeLayer(tileLayer); tileLayer = null; }
  const p = TILES[mode] || TILES.satellite;
  tileLayer = L.tileLayer(p.url, { attribution: p.attr, maxZoom: 18 });
  tileLayer.on("tileerror", () => {
    tileErrs += 1;
    if (tileErrs >= 4 && activeLayer !== "offline") {
      if (mode === "satellite") applyMapLayer("osm");
      else showOfflineMap("Map: Auto-Offline Fallback");
    }
  });
  tileLayer.addTo(map);
  setMapBadge(`Map: ${p.label}`);
  setTimeout(() => map && map.invalidateSize(), 200);
}

function fillFormFromFarm(f) {
  document.getElementById("f-name").value = f.name;
  document.getElementById("f-crop").value = f.crop;
  document.getElementById("f-area").value = f.area_acres;
  document.getElementById("f-lat").value = f.lat;
  document.getElementById("f-lng").value = f.lng;
  document.getElementById("f-ndvi").value = f.ndvi;
  document.getElementById("f-ndwi").value = f.ndwi;
  document.getElementById("f-evi").value = f.evi;
  document.getElementById("f-sm").value = f.soil_moisture_pct;
  document.getElementById("f-temp").value = f.temp_c;
  document.getElementById("f-rain").value = f.rainfall_mm;
}

async function initApp() {
  document.getElementById("offline-farm-canvas").addEventListener("click", (ev) => {
    const c = ev.currentTarget;
    const rect = c.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    for (const pt of offlinePts) {
      if (Math.hypot(mx - pt.x, my - pt.y) <= pt.r) {
        fillFormFromFarm(pt.farm);
        document.getElementById("offline-farm-tip").textContent = `Loaded ${pt.farm.name} (${pt.farm.crop}) — NDVI: ${pt.farm.ndvi}, NDWI: ${pt.farm.ndwi}`;
        runAnalyze();
        return;
      }
    }
  });

  if (typeof L === "undefined") await new Promise((r) => setTimeout(r, 900));

  await refreshAIStatus();
  const fData = await api("/api/farms");
  farmsCache = fData.farms || [];

  if (typeof L !== "undefined") {
    map = L.map("agri-map", { preferCanvas: true }).setView([18.0, 79.3], 7);
    farmsCache.forEach((f) => {
      const col = ndviColor(f.ndvi);
      L.circleMarker([f.lat, f.lng], { radius: 9, color: "#fff", weight: 2, fillColor: col, fillOpacity: 0.9 })
        .addTo(map)
        .bindPopup(`<b>🌱 ${esc(f.name)}</b><br/>Crop: ${esc(f.crop)}<br/>NDVI: ${f.ndvi} | NDWI: ${f.ndwi}`)
        .on("click", () => { fillFormFromFarm(f); runAnalyze(); });
    });
    map.on("click", async (e) => {
      const sample = await api("/api/satellite/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lat: e.latlng.lat, lng: e.latlng.lng }),
      });
      fillFormFromFarm(sample);
      runAnalyze();
    });
    applyMapLayer("satellite");
    window.addEventListener("resize", () => {
      if (map) map.invalidateSize();
      if (activeLayer === "offline") drawOfflineFarmCanvas();
    });
  } else {
    showOfflineMap("Map: Offline Geo-Canvas");
  }

  runAnalyze();
}

function renderMetrics(m) {
  if (!m) return;
  document.getElementById("metrics-strip").innerHTML = `
    <span><strong>Training Dataset:</strong> ${esc(m.dataset_source)} (${m.total_rows} rows)</span>
    <span><strong>Farm Parcels:</strong> ${esc(m.farms_source)} (${farmsCache.length} sites)</span>
    <span><strong>Hold-out Accuracy:</strong> ${m.holdout_accuracy_pct}%</span>
    <span><strong>Macro-F1:</strong> ${m.holdout_macro_f1}</span>
  `;
}

async function runAnalyze() {
  const errEl = document.getElementById("analyze-err");
  const btn = document.getElementById("analyze-btn");
  errEl.style.display = "none";
  btn.disabled = true;
  try {
    const res = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        field_name: document.getElementById("f-name").value,
        crop: document.getElementById("f-crop").value,
        area_acres: parseFloat(document.getElementById("f-area").value),
        lat: parseFloat(document.getElementById("f-lat").value),
        lng: parseFloat(document.getElementById("f-lng").value),
        ndvi: parseFloat(document.getElementById("f-ndvi").value),
        ndwi: parseFloat(document.getElementById("f-ndwi").value),
        evi: parseFloat(document.getElementById("f-evi").value),
        soil_moisture_pct: parseFloat(document.getElementById("f-sm").value),
        temp_c: parseFloat(document.getElementById("f-temp").value),
        rainfall_mm: parseFloat(document.getElementById("f-rain").value),
      }),
    });
    renderMetrics(res.model_metrics);
    document.getElementById("result-card").style.display = "block";
    const ban = document.getElementById("res-banner");
    ban.className = `banner banner-${res.severity}`;
    ban.textContent = `${res.field_name} (${res.crop}) → ${res.health_class} | Irrigation Urgency: ${res.irrigation.urgency}`;

    document.getElementById("r-score").textContent = `${res.health_score}/100`;
    document.getElementById("r-conf").textContent = `${res.model_confidence_pct}%`;
    document.getElementById("r-lpa").textContent = `${res.irrigation.liters_per_acre.toLocaleString()} L`;
    document.getElementById("r-tot").textContent = `${res.irrigation.total_liters.toLocaleString()} L`;
    document.getElementById("r-advice").textContent = res.irrigation.advice;
    lastAdviceText = `${res.field_name}. Crop health status is ${res.health_class.replace(/_/g, " ")} with a score of ${res.health_score} out of 100. Recommended water is ${res.irrigation.total_liters} liters. ${res.irrigation.advice}`;

    if (typeof Chart !== "undefined") {
      const ctx = document.getElementById("ndvi-chart").getContext("2d");
      if (ndviChart) ndviChart.destroy();
      ndviChart = new Chart(ctx, {
        type: "line",
        data: {
          labels: res.ndvi_trend.map((x) => x.week),
          datasets: [{ label: "5-Week Satellite NDVI Trend", data: res.ndvi_trend.map((x) => x.ndvi), borderColor: "#15803d", backgroundColor: "rgba(21,128,61,0.14)", fill: true, tension: 0.25 }],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } },
      });
    }
  } catch (err) {
    errEl.textContent = err.message;
    errEl.style.display = "block";
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("analyze-form").addEventListener("submit", (e) => { e.preventDefault(); runAnalyze(); });
document.getElementById("speak-plan-btn").addEventListener("click", () => speakOut(lastAdviceText));
document.getElementById("map-layer").addEventListener("change", (e) => applyMapLayer(e.target.value));

// 1-Click Presets
document.getElementById("pre-healthy").addEventListener("click", () => { if (farmsCache[0]) { fillFormFromFarm(farmsCache[0]); runAnalyze(); } });
document.getElementById("pre-drought").addEventListener("click", () => { if (farmsCache[1]) { fillFormFromFarm(farmsCache[1]); runAnalyze(); } });
document.getElementById("pre-critical").addEventListener("click", () => { if (farmsCache[2]) { fillFormFromFarm(farmsCache[2]); runAnalyze(); } });

// Live CSV Retrain
document.getElementById("retrain-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("retrain-out");
  const f = document.getElementById("retrain-file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  try {
    const res = await api("/api/dataset/retrain", { method: "POST", body: fd });
    renderMetrics(res.metrics);
    out.innerHTML = `<div class="banner banner-ok">Retrained on ${res.metrics.total_rows} rows (Acc=${res.metrics.holdout_accuracy_pct}%, F1=${res.metrics.holdout_macro_f1})!</div>`;
  } catch (err) {
    out.innerHTML = `<div class="banner banner-err">${esc(err.message)}</div>`;
  }
});

// UI Controls, Language, Tabs, AI Settings
document.getElementById("toggle-guide-btn").addEventListener("click", () => {
  const g = document.getElementById("guide-card");
  g.style.display = g.style.display === "none" ? "block" : "none";
});
document.getElementById("hide-guide-btn").addEventListener("click", () => { document.getElementById("guide-card").style.display = "none"; });

document.querySelectorAll(".lang-btn").forEach((b) => {
  b.addEventListener("click", () => {
    currentLang = b.dataset.lang;
    document.querySelectorAll(".lang-btn").forEach((x) => x.classList.toggle("active", x === b));
    document.getElementById("ui-title").textContent = I18N[currentLang].title;
    document.getElementById("ui-sub").textContent = I18N[currentLang].sub;
  });
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "history") loadHistory();
    if (btn.dataset.tab === "monitor" && map) setTimeout(() => map.invalidateSize(), 150);
  });
});

async function refreshAIStatus() {
  try {
    const st = await api("/api/ai-config");
    document.getElementById("nav-ai-mode").textContent = st.active_mode === "gemini" ? `Gemini (${st.gemini_model})` : "Offline Advisor";
    const sel = document.getElementById("cfg-model");
    if (sel && st.gemini_model) sel.value = st.gemini_model;
  } catch (_) {}
}
const aiModal = document.getElementById("ai-modal");
document.getElementById("open-ai-modal").addEventListener("click", () => aiModal.classList.add("open"));
document.getElementById("close-ai-modal").addEventListener("click", () => aiModal.classList.remove("open"));
document.getElementById("ai-config-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("ai-cfg-out");
  const st = await api("/api/ai-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ gemini_api_key: document.getElementById("cfg-key").value, gemini_model: document.getElementById("cfg-model").value }),
  });
  out.innerHTML = `<div class="banner banner-ok">Saved! Mode: ${st.active_mode === "gemini" ? `Gemini (${st.gemini_model})` : "Offline Advisor"}</div>`;
  refreshAIStatus();
});

// Advisor Chat
async function sendChat(q) {
  const box = document.getElementById("chat-box");
  const btn = document.getElementById("chat-btn");
  const inp = document.getElementById("chat-input");
  box.innerHTML += `<div class="msg msg-user">${esc(q)}</div>`;
  const tid = `t-${Date.now()}`;
  box.innerHTML += `<div class="msg msg-ai" id="${tid}" style="opacity:0.7;">⏳ Analyzing...</div>`;
  box.scrollTop = box.scrollHeight;
  btn.disabled = true; inp.disabled = true;
  try {
    const res = await api("/api/advisor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, language: currentLang, history: chatHistory.slice(-4) }),
    });
    document.getElementById(tid)?.remove();
    chatHistory.push({ role: "user", text: q }, { role: "assistant", text: res.reply });
    box.innerHTML += `<div class="msg msg-ai">${esc(res.reply)}<div style="font-size:0.71rem; color:var(--muted); margin-top:4px;">via ${esc(res.provider)}</div></div>`;
  } catch (err) {
    document.getElementById(tid)?.remove();
    box.innerHTML += `<div class="msg msg-ai" style="color:var(--danger);">Error: ${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false; inp.disabled = false; inp.focus();
    box.scrollTop = box.scrollHeight;
  }
}

document.getElementById("chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const inp = document.getElementById("chat-input");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  sendChat(q);
});
document.querySelectorAll(".chat-quick").forEach((c) => c.addEventListener("click", () => sendChat(c.dataset.q)));
document.getElementById("clear-chat-btn").addEventListener("click", () => {
  chatHistory.length = 0;
  document.getElementById("chat-box").innerHTML = `<div class="msg msg-ai">Chat cleared! Ask about NDVI/NDWI, irrigation schedules, or stress recovery.</div>`;
});

// History
async function loadHistory() {
  const data = await api("/api/scans");
  document.getElementById("scans-tbody").innerHTML = data.scans
    .map(
      (s) => `
      <tr>
        <td>#${s.id}</td>
        <td><strong>${esc(s.field_name)}</strong><br/><span style="font-size:0.78rem; color:var(--muted);">${esc(s.crop)} (${s.area_acres} ac)</span></td>
        <td>${s.ndvi} / ${s.ndwi}</td>
        <td><strong>${esc(s.health_class)}</strong> (${s.health_score}/100)</td>
        <td>${s.total_liters.toLocaleString()} L</td>
        <td>${s.irrigated ? "✅ Irrigated" : `<button class="btn btn-secondary btn-sm" onclick="markIrrigated(${s.id})">Mark Irrigated</button>`}</td>
      </tr>`
    )
    .join("");
}
async function markIrrigated(id) { await api(`/api/scans/${id}/irrigate`, { method: "POST" }); loadHistory(); }
document.getElementById("reset-demo-btn").addEventListener("click", async () => {
  if (!confirm("Reset saved scans to the 4 seeded demo parcels?")) return;
  await api("/api/demo/reset", { method: "POST" });
  loadHistory();
});

document.addEventListener("DOMContentLoaded", initApp);
