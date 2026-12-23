"""Automated Red-Hat Security, Map-Header, CSV-ML & Edge-Case Test Suite for AI CropSense (Project #7)."""
import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:5000"


def req(path, method="GET", body=None):
    hdrs = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    r = urllib.request.Request(f"{BASE}{path}", data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            lower_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, lower_hdrs, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, {}, json.loads(raw)
        except Exception:
            return e.code, {}, raw[:160]


# 1. Health + Map-Safe Referrer Header + CSV-Loaded Model Metrics
st, hdrs, res = req("/api/health")
assert st == 200 and hdrs.get("x-frame-options") == "DENY" and hdrs.get("x-content-type-options") == "nosniff"
assert hdrs.get("referrer-policy") == "strict-origin-when-cross-origin"
assert res["model_metrics"]["dataset_source"] == "csv:crop_satellite_training.csv"
assert res["model_metrics"]["holdout_accuracy_pct"] >= 90.0
print(f"[PASS] 1. Health, Map-Safe Referrer & CSV-ML -> Acc={res['model_metrics']['holdout_accuracy_pct']}%, F1={res['model_metrics']['holdout_macro_f1']}, Farms={res['farms_count']}")

# 2. Healthy Paddy vs Water-Stressed Cotton vs Critical Chilli ML Separation
_, _, healthy = req("/api/analyze", "POST", {
    "field_name": "Jagtial Paddy", "crop": "Paddy (Rice)", "area_acres": 4.0, "lat": 18.7895, "lng": 78.9120,
    "ndvi": 0.79, "ndwi": 0.35, "evi": 0.63, "soil_moisture_pct": 66.0, "temp_c": 29.0, "rainfall_mm": 45.0,
})
_, _, drought = req("/api/analyze", "POST", {
    "field_name": "Karimnagar Cotton", "crop": "Cotton", "area_acres": 5.0, "lat": 18.4386, "lng": 79.1288,
    "ndvi": 0.42, "ndwi": -0.10, "evi": 0.30, "soil_moisture_pct": 20.0, "temp_c": 38.5, "rainfall_mm": 2.0,
})
_, _, critical = req("/api/analyze", "POST", {
    "field_name": "Warangal Chilli", "crop": "Red Chilli", "area_acres": 3.0, "lat": 17.9689, "lng": 79.5941,
    "ndvi": 0.21, "ndwi": -0.25, "evi": 0.15, "soil_moisture_pct": 12.0, "temp_c": 42.0, "rainfall_mm": 0.0,
})
assert healthy["health_class"] == "HEALTHY_OPTIMAL" and healthy["irrigation"]["total_liters"] == 0
assert drought["health_class"] == "WATER_STRESS_DROUGHT" and drought["irrigation"]["total_liters"] > 0
assert critical["health_class"] == "CRITICAL_CROP_STRESS" and critical["severity"] == "CRITICAL"
print(f"[PASS] 2. ML Separation & Smart Irrigation -> Healthy=0L, Drought={drought['irrigation']['total_liters']}L, Critical={critical['health_class']}")

# 3. Adversarial NaN / Out-of-Bounds / Type Confusion Rejection (expect 400, NEVER 500)
for label, bad in [
    ("NDVI > 1.0", {"ndvi": 1.8, "ndwi": 0.1, "soil_moisture_pct": 40, "temp_c": 30}),
    ("NaN Soil Moisture", {"ndvi": 0.6, "ndwi": 0.1, "soil_moisture_pct": "NaN", "temp_c": 30}),
    ("Infinity Temp", {"ndvi": 0.6, "ndwi": 0.1, "soil_moisture_pct": 40, "temp_c": "Infinity"}),
    ("Lat > 90", {"lat": 120.0, "lng": 79.0, "ndvi": 0.6, "ndwi": 0.1, "soil_moisture_pct": 40, "temp_c": 30}),
    ("Bool Area", {"area_acres": True, "ndvi": 0.6, "ndwi": 0.1, "soil_moisture_pct": 40, "temp_c": 30}),
]:
    s, _, _ = req("/api/analyze", "POST", bad)
    assert s == 400, f"Expected 400 for {label}, got {s}"
print("[PASS] 3. All 5 Adversarial/NaN/Bounds Payloads cleanly rejected with HTTP 400")

# 4. Satellite Point Sampler (Custom Click + Bounds Guard)
st_ok, _, pt = req("/api/satellite/sample", "POST", {"lat": 18.25, "lng": 79.40})
st_bad, _, _ = req("/api/satellite/sample", "POST", {"lat": -140.0, "lng": 79.40})
assert st_ok == 200 and -1.0 <= pt["ndvi"] <= 1.0 and st_bad == 400
print(f"[PASS] 4. Satellite Click Sampler -> custom NDVI={pt['ndvi']}, out-of-bounds blocked (400)")

# 5. Hybrid Multilingual AI Advisor Intents (Status, NDVI Explain, Irrigation, Off-topic)
_, _, a_st = req("/api/advisor", "POST", {"question": "is ai working", "language": "en"})
_, _, a_nd = req("/api/advisor", "POST", {"question": "what does NDVI mean?", "language": "en"})
_, _, a_ir = req("/api/advisor", "POST", {"question": "how much water should I irrigate?", "language": "en"})
_, _, a_off = req("/api/advisor", "POST", {"question": "who won the cricket match?", "language": "en"})
assert "AI Status:" in a_st["reply"] and "NDVI" in a_nd["reply"] and a_ir["reply"] != a_off["reply"]
print(f"[PASS] 5. Hybrid AI Advisor Intents -> status_provider={a_st['provider']}, distinct_replies=True")

# 6. SQLi in Field Name Safely Parameterized
st_sqli, _, _ = req("/api/analyze", "POST", {
    "field_name": "'; DROP TABLE field_scans; --", "crop": "Cotton", "area_acres": 2.0,
    "ndvi": 0.65, "ndwi": 0.20, "soil_moisture_pct": 55, "temp_c": 30, "rainfall_mm": 25,
})
assert st_sqli == 200
print("[PASS] 6. SQLi in field_name safely parameterized (200)")

# 7. Clean Demo Reset
st_r, _, _ = req("/api/demo/reset", "POST")
assert st_r == 200
print("[PASS] 7. Demo Reset clean — all 7 Red-Hat suites PASSED with zero 500 errors!")
