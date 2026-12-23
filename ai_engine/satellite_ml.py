"""CSV-Driven Sentinel-2 Spectral ML Crop Health Classifier & Smart Irrigation Engine (AI CropSense)."""
import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CSV = ROOT_DIR / "data" / "crop_satellite_training.csv"
DEFAULT_FARMS_CSV = ROOT_DIR / "data" / "telangana_farms.csv"

CLASSES = [
    "HEALTHY_OPTIMAL",
    "MODERATE_WATCH",
    "WATER_STRESS_DROUGHT",
    "CRITICAL_CROP_STRESS",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

CROP_WATER_FACTORS = {
    "paddy (rice)": 1.35,
    "paddy": 1.35,
    "rice": 1.35,
    "cotton": 1.0,
    "red chilli": 1.1,
    "chilli": 1.1,
    "turmeric": 1.15,
    "maize": 0.95,
    "groundnut": 0.85,
    "tomato": 1.2,
    "soybean": 0.9,
}


def parse_finite_float(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        raise ValueError(f"'{name}' must be numeric, not boolean.")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be finite (NaN/Infinity rejected).")
    if num < lo or num > hi:
        raise ValueError(f"'{name}' must be between {lo} and {hi}.")
    return num


def load_farms_csv(csv_path: Path | None = None) -> tuple[list[dict[str, Any]], str]:
    path = csv_path or DEFAULT_FARMS_CSV
    if not path.exists():
        return [], "missing_csv"
    farms = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                farms.append({
                    "id": row["id"].strip(),
                    "name": row["name"].strip(),
                    "district": row.get("district", "").strip(),
                    "state": row.get("state", "Telangana").strip(),
                    "crop": row.get("crop", "Paddy (Rice)").strip(),
                    "stage": row.get("stage", "Vegetative").strip(),
                    "area_acres": float(row.get("area_acres", 2.0)),
                    "lat": float(row["lat"]),
                    "lng": float(row["lng"]),
                    "ndvi": float(row["ndvi"]),
                    "ndwi": float(row["ndwi"]),
                    "evi": float(row["evi"]),
                    "soil_moisture_pct": float(row["soil_moisture_pct"]),
                    "temp_c": float(row["temp_c"]),
                    "rainfall_mm": float(row["rainfall_mm"]),
                })
            except (KeyError, ValueError):
                continue
    return farms, f"csv:{path.name}"


class CropSenseEngine:
    """
    Trains a RandomForestClassifier on Sentinel-2 spectral indices (NDVI, NDWI, EVI)
    plus agro-meteorological features (Soil Moisture %, Temp C, 7-day Rainfall mm)
    to diagnose crop stress, score field health (0-100), and schedule smart irrigation.
    """

    def __init__(self, train_csv: Path | None = None, farms_csv: Path | None = None) -> None:
        self.train_csv = train_csv or DEFAULT_TRAIN_CSV
        self.farms, self.farms_source = load_farms_csv(farms_csv)
        self.metrics: dict[str, Any] = {}
        self.model: RandomForestClassifier | None = None

        if self.train_csv.exists():
            self.train_from_csv_text(self.train_csv.read_text(encoding="utf-8"), source_label=f"csv:{self.train_csv.name}")
        else:
            self._train_synthetic_fallback()

    def _fit_and_score(self, X: np.ndarray, y: np.ndarray, source_label: str) -> dict[str, Any]:
        if len(X) < 40:
            raise ValueError("Dataset must contain at least 40 labeled rows across crop health classes.")
        unique_classes = np.unique(y)
        strat = y if len(unique_classes) >= 2 and all(np.sum(y == c) >= 4 for c in unique_classes) else None

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=strat, random_state=7070)
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=7070)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)

        self.model = clf
        self.metrics = {
            "dataset_source": source_label,
            "farms_source": self.farms_source,
            "total_rows": int(len(X)),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "holdout_accuracy_pct": round(float(accuracy_score(y_te, preds)) * 100.0, 2),
            "holdout_macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
            "algorithm": "RandomForestClassifier (100 trees, Sentinel-2 NDVI/NDWI/EVI + Weather)",
        }
        return self.metrics

    def train_from_csv_text(self, csv_text: str, source_label: str = "uploaded_csv") -> dict[str, Any]:
        reader = csv.DictReader(io.StringIO(csv_text))
        if not reader.fieldnames:
            raise ValueError("CSV file is empty or missing headers.")

        X_rows, y_rows = [], []
        for row in reader:
            norm = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
            lbl = norm.get("health_class", "").upper()
            if lbl not in CLASS_TO_IDX:
                continue
            try:
                ndvi = parse_finite_float(norm["ndvi"], "ndvi", -1.0, 1.0)
                ndwi = parse_finite_float(norm["ndwi"], "ndwi", -1.0, 1.0)
                evi = parse_finite_float(norm["evi"], "evi", -1.0, 1.0)
                sm = parse_finite_float(norm["soil_moisture_pct"], "soil_moisture_pct", 0.0, 100.0)
                temp = parse_finite_float(norm["temp_c"], "temp_c", -10.0, 60.0)
                rain = parse_finite_float(norm["rainfall_mm"], "rainfall_mm", 0.0, 500.0)
                X_rows.append([ndvi, ndwi, evi, sm, temp, rain])
                y_rows.append(CLASS_TO_IDX[lbl])
            except (KeyError, ValueError):
                continue

        if len(X_rows) < 40:
            raise ValueError("Need at least 40 valid rows with columns: ndvi, ndwi, evi, soil_moisture_pct, temp_c, rainfall_mm, health_class.")
        return self._fit_and_score(np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32), source_label)

    def _train_synthetic_fallback(self) -> None:
        rng = np.random.default_rng(7070)
        X_rows, y_rows = [], []
        for _ in range(300):
            X_rows.append([rng.uniform(0.65, 0.92), rng.uniform(0.18, 0.55), rng.uniform(0.48, 0.78), rng.uniform(48, 82), rng.uniform(22, 33), rng.uniform(20, 95)])
            y_rows.append(0)
            X_rows.append([rng.uniform(0.46, 0.64), rng.uniform(0.02, 0.22), rng.uniform(0.32, 0.50), rng.uniform(32, 52), rng.uniform(29, 36.5), rng.uniform(8, 32)])
            y_rows.append(1)
            X_rows.append([rng.uniform(0.30, 0.50), rng.uniform(-0.25, 0.01), rng.uniform(0.20, 0.38), rng.uniform(14, 30), rng.uniform(34.5, 43), rng.uniform(0, 10)])
            y_rows.append(2)
            X_rows.append([rng.uniform(0.05, 0.30), rng.uniform(-0.45, -0.10), rng.uniform(0.05, 0.24), rng.uniform(5, 22), rng.uniform(36, 46.5), rng.uniform(0, 6)])
            y_rows.append(3)
        self._fit_and_score(np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32), "synthetic_fallback")

    def sample_spectral_at_point(self, lat: Any, lng: Any) -> dict[str, Any]:
        """Deterministically estimates Sentinel-2-like indices for any clicked coordinate (or returns nearest known parcel)."""
        lat_f = parse_finite_float(lat, "lat", -90.0, 90.0)
        lng_f = parse_finite_float(lng, "lng", -180.0, 180.0)

        # Check if clicked near one of our curated Telangana/AP parcels (within ~8 km)
        for farm in self.farms:
            if abs(farm["lat"] - lat_f) <= 0.07 and abs(farm["lng"] - lng_f) <= 0.07:
                return dict(farm)

        # Deterministic spatial hash for custom field clicks (reproducible for same lat/lng)
        seed = int(abs(round(lat_f * 10000) * 73856093 ^ round(lng_f * 10000) * 19349663)) % (2**31)
        rng = np.random.default_rng(seed)
        ndvi = round(float(rng.uniform(0.28, 0.84)), 3)
        ndwi = round(float(np.clip(ndvi - 0.44 + rng.normal(0, 0.07), -0.35, 0.45)), 3)
        evi = round(float(np.clip(ndvi * 0.78 + rng.normal(0, 0.03), 0.1, 0.78)), 3)
        sm = round(float(np.clip((ndwi + 0.35) * 95.0, 10.0, 80.0)), 1)
        temp = round(float(np.clip(40.5 - sm * 0.16 + rng.normal(0, 1.2), 24.0, 44.0)), 1)
        rain = round(float(np.clip((sm - 18.0) * 0.85, 0.0, 65.0)), 1)
        return {
            "id": "custom_pin",
            "name": f"Custom Field ({lat_f:.4f}, {lng_f:.4f})",
            "district": "Custom Coordinates",
            "state": "India",
            "crop": "Paddy (Rice)",
            "stage": "Vegetative",
            "area_acres": 3.0,
            "lat": round(lat_f, 5),
            "lng": round(lng_f, 5),
            "ndvi": ndvi,
            "ndwi": ndwi,
            "evi": evi,
            "soil_moisture_pct": sm,
            "temp_c": temp,
            "rainfall_mm": rain,
        }

    def analyze_field(self, payload: dict[str, Any]) -> dict[str, Any]:
        lat = parse_finite_float(payload.get("lat", 18.4386), "lat", -90.0, 90.0)
        lng = parse_finite_float(payload.get("lng", 79.1288), "lng", -180.0, 180.0)
        ndvi = parse_finite_float(payload.get("ndvi"), "ndvi", -1.0, 1.0)
        ndwi = parse_finite_float(payload.get("ndwi"), "ndwi", -1.0, 1.0)
        evi = parse_finite_float(payload.get("evi", round(ndvi * 0.78, 3)), "evi", -1.0, 1.0)
        sm = parse_finite_float(payload.get("soil_moisture_pct"), "soil_moisture_pct", 0.0, 100.0)
        temp = parse_finite_float(payload.get("temp_c"), "temp_c", -10.0, 60.0)
        rain = parse_finite_float(payload.get("rainfall_mm", 10.0), "rainfall_mm", 0.0, 500.0)
        area = parse_finite_float(payload.get("area_acres", 2.0), "area_acres", 0.1, 5000.0)

        crop = str(payload.get("crop", "Paddy (Rice)")).strip()[:60] or "Paddy (Rice)"
        stage = str(payload.get("stage", "Vegetative")).strip()[:40] or "Vegetative"
        field_name = str(payload.get("field_name", f"Field ({lat:.4f}, {lng:.4f})")).strip()[:120]

        vec = np.array([[ndvi, ndwi, evi, sm, temp, rain]], dtype=np.float32)
        pred_idx = int(self.model.predict(vec)[0])
        proba = float(np.max(self.model.predict_proba(vec)[0]))
        cls_name = CLASSES[pred_idx]

        # Domain safety guardrail: very low NDVI (<0.24) always flags critical stress
        if ndvi < 0.24:
            cls_name = "CRITICAL_CROP_STRESS"
        elif sm < 20.0 and ndwi < -0.05 and cls_name == "HEALTHY_OPTIMAL":
            cls_name = "WATER_STRESS_DROUGHT"

        # Transparent 0-100 Satellite Health Score
        ndvi_pts = max(0.0, min(45.0, ((ndvi - 0.1) / 0.75) * 45.0))
        ndwi_pts = max(0.0, min(25.0, ((ndwi + 0.3) / 0.7) * 25.0))
        sm_pts = max(0.0, min(20.0, (sm / 65.0) * 20.0))
        temp_pts = max(0.0, min(10.0, (44.0 - max(26.0, temp)) / 18.0 * 10.0))
        health_score = round(min(99.0, max(12.0, ndvi_pts + ndwi_pts + sm_pts + temp_pts)), 1)

        # Smart Irrigation Volume & Schedule Calculator (Liters / Acre & Total)
        crop_mult = CROP_WATER_FACTORS.get(crop.lower(), 1.0)
        target_sm = 58.0 if "paddy" in crop.lower() or "rice" in crop.lower() else 45.0
        deficit_pct = max(0.0, target_sm - sm)
        rain_credit = min(deficit_pct, rain * 0.45)
        net_deficit = max(0.0, deficit_pct - rain_credit)

        liters_per_acre = int(round(net_deficit * 650.0 * crop_mult))
        total_liters = int(round(liters_per_acre * area))

        if cls_name == "CRITICAL_CROP_STRESS":
            severity, urgency, schedule = "CRITICAL", "IMMEDIATE (Today 05:30 AM / 06:00 PM)", "Emergency drip/furrow irrigation + immediate field scouting for pest or fungal blight."
        elif cls_name == "WATER_STRESS_DROUGHT":
            severity, urgency, schedule = "HIGH", "URGENT (Within 12 Hours)", "Irrigate early morning or evening to cut evaporation loss by ~30%; apply organic mulch."
        elif cls_name == "MODERATE_WATCH":
            severity, urgency, schedule = "MEDIUM", "SCHEDULED (Next 24-48 Hours)", "Light supplemental watering + check foliar nitrogen/micronutrient levels."
        else:
            severity, urgency, schedule = "LOW", "HOLD IRRIGATION (Check in 3-4 Days)", "Canopy vigor and soil moisture are optimal — skip irrigation to save water & pump power."

        # Simulated 5-week NDVI history curve leading up to current reading (for Chart.js trend)
        trend_deltas = {
            "HEALTHY_OPTIMAL": [-0.07, -0.05, -0.03, -0.01, 0.0],
            "MODERATE_WATCH": [0.05, 0.04, 0.02, 0.01, 0.0],
            "WATER_STRESS_DROUGHT": [0.14, 0.11, 0.07, 0.03, 0.0],
            "CRITICAL_CROP_STRESS": [0.24, 0.19, 0.12, 0.05, 0.0],
        }[cls_name]
        ndvi_trend = [
            {"week": f"Week -{4-i}" if i < 4 else "Current", "ndvi": round(max(0.05, min(0.95, ndvi + d)), 3)}
            for i, d in enumerate(trend_deltas)
        ]

        return {
            "field_name": field_name,
            "crop": crop,
            "stage": stage,
            "area_acres": round(area, 2),
            "lat": round(lat, 5),
            "lng": round(lng, 5),
            "indices": {"ndvi": round(ndvi, 3), "ndwi": round(ndwi, 3), "evi": round(evi, 3)},
            "weather": {"soil_moisture_pct": round(sm, 1), "temp_c": round(temp, 1), "rainfall_mm": round(rain, 1)},
            "health_class": cls_name,
            "severity": severity,
            "health_score": health_score,
            "model_confidence_pct": round(proba * 100.0, 1),
            "irrigation": {
                "urgency": urgency,
                "liters_per_acre": liters_per_acre,
                "total_liters": total_liters,
                "advice": schedule,
            },
            "ndvi_trend": ndvi_trend,
            "model_metrics": self.metrics,
        }
