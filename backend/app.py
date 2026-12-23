"""Production-hardened Flask backend for AI CropSense (Satellite-Based Smart Agriculture)."""
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from ai_engine.agri_advisor import CropSenseAdvisor
from ai_engine.satellite_ml import CropSenseEngine
from backend.database import FieldScan, SessionLocal, init_db

ROOT_DIR = Path(__file__).resolve().parent.parent
MAX_CSV_BYTES = 5 * 1024 * 1024
CHAT_RATE_MAX = 25
CHAT_WINDOW = 60
_chat_hits: dict[str, deque[float]] = defaultdict(deque)

init_db()
crop_engine = CropSenseEngine()
advisor = CropSenseAdvisor()

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "frontend" / "templates"),
    static_folder=str(ROOT_DIR / "frontend" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_BYTES


@app.errorhandler(413)
def handle_too_large(_exc):
    return jsonify({"error": "Uploaded file exceeds 5 MB limit."}), 413


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    # Map-safe Referrer-Policy so Esri Satellite & OSM Street tiles never return 403
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _check_chat_rate(client_ip: str) -> bool:
    now = time.monotonic()
    bucket = _chat_hits[client_ip]
    while bucket and (now - bucket[0]) > CHAT_WINDOW:
        bucket.popleft()
    if len(bucket) >= CHAT_RATE_MAX:
        return False
    bucket.append(now)
    return True


def _bootstrap_seed_scans() -> None:
    db = SessionLocal()
    try:
        if db.query(FieldScan).count() > 0 or not crop_engine.farms:
            return
        for f in crop_engine.farms[:4]:
            res = crop_engine.analyze_field({**f, "field_name": f["name"]})
            db.add(FieldScan(
                field_name=res["field_name"], crop=res["crop"], stage=res["stage"], area_acres=res["area_acres"],
                lat=res["lat"], lng=res["lng"], ndvi=res["indices"]["ndvi"], ndwi=res["indices"]["ndwi"],
                evi=res["indices"]["evi"], soil_moisture_pct=res["weather"]["soil_moisture_pct"],
                temp_c=res["weather"]["temp_c"], rainfall_mm=res["weather"]["rainfall_mm"],
                health_class=res["health_class"], severity=res["severity"], health_score=res["health_score"],
                liters_per_acre=res["irrigation"]["liters_per_acre"], total_liters=res["irrigation"]["total_liters"],
            ))
        db.commit()
    finally:
        db.close()


_bootstrap_seed_scans()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    db = SessionLocal()
    try:
        return jsonify({
            "status": "ok",
            "farms_count": len(crop_engine.farms),
            "scans_logged": db.query(FieldScan).count(),
            "model_metrics": crop_engine.metrics,
            "ai": advisor.get_status(),
        })
    finally:
        db.close()


@app.route("/api/ai-config", methods=["GET", "POST"])
def api_ai_config():
    if request.method == "GET":
        return jsonify(advisor.get_status())
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    return jsonify(advisor.configure(
        api_key=payload.get("gemini_api_key"),
        model_name=payload.get("gemini_model"),
    ))


@app.route("/api/farms", methods=["GET"])
def api_farms():
    return jsonify({
        "count": len(crop_engine.farms),
        "source": crop_engine.farms_source,
        "farms": crop_engine.farms,
    })


@app.route("/api/satellite/sample", methods=["POST"])
def api_sample_satellite():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        sample = crop_engine.sample_spectral_at_point(payload.get("lat"), payload.get("lng"))
        return jsonify(sample)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        res = crop_engine.analyze_field(payload)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid field parameters: {exc}"}), 400

    db = SessionLocal()
    try:
        row = FieldScan(
            field_name=res["field_name"], crop=res["crop"], stage=res["stage"], area_acres=res["area_acres"],
            lat=res["lat"], lng=res["lng"], ndvi=res["indices"]["ndvi"], ndwi=res["indices"]["ndwi"],
            evi=res["indices"]["evi"], soil_moisture_pct=res["weather"]["soil_moisture_pct"],
            temp_c=res["weather"]["temp_c"], rainfall_mm=res["weather"]["rainfall_mm"],
            health_class=res["health_class"], severity=res["severity"], health_score=res["health_score"],
            liters_per_acre=res["irrigation"]["liters_per_acre"], total_liters=res["irrigation"]["total_liters"],
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        res["scan_id"] = row.id
        return jsonify(res)
    finally:
        db.close()


@app.route("/api/scans", methods=["GET"])
def api_scans():
    db = SessionLocal()
    try:
        rows = db.query(FieldScan).order_by(FieldScan.id.desc()).limit(30).all()
        return jsonify({"count": len(rows), "scans": [r.to_dict() for r in rows]})
    finally:
        db.close()


@app.route("/api/scans/<int:scan_id>/irrigate", methods=["POST"])
def api_mark_irrigated(scan_id: int):
    db = SessionLocal()
    try:
        row = db.get(FieldScan, scan_id)
        if not row:
            return jsonify({"error": "Scan record not found."}), 404
        row.irrigated = True
        db.commit()
        return jsonify({"status": "irrigated", "id": scan_id})
    finally:
        db.close()


@app.route("/api/dataset/retrain", methods=["POST"])
def api_retrain():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400
    f = request.files["file"]
    fname = (f.filename or "crop.csv").lower()
    if not fname.endswith(".csv"):
        return jsonify({"error": "Only .csv training datasets are supported."}), 400
    raw = f.read()
    if not raw:
        return jsonify({"error": "Uploaded CSV file is empty."}), 400
    try:
        metrics = crop_engine.train_from_csv_text(raw.decode("utf-8", errors="replace"), source_label=f"uploaded:{fname}")
        return jsonify({"status": "retrained", "metrics": metrics})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/advisor", methods=["POST"])
def api_advisor():
    client_ip = request.remote_addr or "local"
    if not _check_chat_rate(client_ip):
        return jsonify({"error": "Rate limit reached (max 25 messages/minute). Please wait."}), 429

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    q = str(payload.get("question", "")).strip()
    if len(q) < 1:
        return jsonify({"error": "Please enter a farming question."}), 400
    if len(q) > 600:
        return jsonify({"error": "Question is too long (max 600 characters)."}), 400

    lang = str(payload.get("language", "en")).strip().lower()
    hist = payload.get("history")
    safe_hist = [m for m in hist if isinstance(m, dict)][:6] if isinstance(hist, list) else None

    db = SessionLocal()
    try:
        latest = db.query(FieldScan).order_by(FieldScan.id.desc()).first()
        ctx = latest.to_dict() if latest else None
    finally:
        db.close()

    return jsonify(advisor.reply(q, language=lang, field_context=ctx, history=safe_hist))


@app.route("/api/demo/reset", methods=["POST"])
def api_demo_reset():
    db = SessionLocal()
    try:
        db.query(FieldScan).delete()
        db.commit()
        _bootstrap_seed_scans()
        return jsonify({"status": "reset_complete"})
    finally:
        db.close()


if __name__ == "__main__":
    print("Starting AI CropSense server at http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
