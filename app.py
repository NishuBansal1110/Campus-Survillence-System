import os
import secrets
from functools import wraps

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

import cv2
import numpy as np

from db import MongoDatabase
from detector import CampusSurveillanceDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)
# Trust reverse proxy headers (Render / Railway / Koyeb / Cloudflare Tunnel)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

_env_secret = os.environ.get("SECRET_KEY", "").strip()
if not _env_secret or "replace-with" in _env_secret:
    print("[Warning] SECRET_KEY is missing or a placeholder in .env; using a temporary session key.")
    _env_secret = secrets.token_hex(32)
app.config["SECRET_KEY"] = _env_secret
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() in ("1", "true", "yes")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB for model uploads

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Initialize MongoDB (authentication + outrage event logs + WebP image storage)
db = MongoDatabase()

# Initialize lightweight Campus Surveillance Detector (ONNX Runtime preferred)
SERVER_CAMERA_ENABLED = os.environ.get("SERVER_CAMERA_ENABLED", "true").lower() in ("1", "true", "yes")
detector = CampusSurveillanceDetector(db=db)
if SERVER_CAMERA_ENABLED:
    detector.start_camera(0)
else:
    print("[App] SERVER_CAMERA_ENABLED=false — running in Browser Webcam (cloud free-tier) mode.")


# ------------------------------------------------------------------
# Authentication helpers
# ------------------------------------------------------------------
def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    user = db.get_user_by_id(user_id)
    if user:
        return user
    # Fallback to session payload if DB blinked temporarily
    if session.get("username"):
        return {
            "id": user_id,
            "username": session.get("username"),
            "email": session.get("email", ""),
            "full_name": session.get("full_name", session.get("username")),
            "role": session.get("role", "operator"),
        }
    return None


def login_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/") or request.path == "/video_feed":
                return jsonify({"status": "error", "message": "Authentication required"}), 401
            return redirect(url_for("login_page"))
        return view_func(*args, **kwargs)

    return wrapper


def _client_ip():
    return request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()


# ------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------
@app.route("/login")
def login_page():
    if session.get("user_id"):
        return redirect(url_for("index"))
    return render_template("login.html", db_status=db.get_status())


@app.route("/logout")
def logout_redirect():
    username = session.get("username", "")
    if username:
        db.log_auth_event(username, "logout", _client_ip(), True)
    session.clear()
    return redirect(url_for("login_page"))


@app.route("/health")
def health_check():
    """Lightweight health check endpoint for cloud hosts (Render / Koyeb / Railway)."""
    return jsonify({
        "status": "ok",
        "runtime": detector.runtime,
        "model": detector.model_name,
        "db_connected": db.is_connected,
        "server_camera_enabled": SERVER_CAMERA_ENABLED,
    })


@app.route("/")
@login_required
def index():
    """Render authenticated campus surveillance dashboard."""
    user = get_current_user()
    return render_template("index.html", user=user, server_camera_enabled=SERVER_CAMERA_ENABLED)


# ------------------------------------------------------------------
# Auth API
# ------------------------------------------------------------------
@app.route("/api/auth/status")
def api_auth_status():
    return jsonify({
        "authenticated": bool(session.get("user_id")),
        "user": get_current_user(),
        "db": db.get_status(),
    })


@app.route("/api/auth/login", methods=["POST"])
def api_auth_login():
    data = request.get_json(silent=True) or {}
    identifier = (data.get("username") or data.get("email") or "").strip()
    password = data.get("password") or ""

    user, err = db.authenticate_user(identifier, password)
    if err:
        db.log_auth_event(identifier, "login", _client_ip(), False, err)
        code = 503 if "MongoDB is not connected" in err else 401
        return jsonify({"status": "error", "message": err}), code

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["email"] = user["email"]
    session["full_name"] = user["full_name"]
    session["role"] = user["role"]
    db.log_auth_event(user["username"], "login", _client_ip(), True)

    return jsonify({"status": "success", "user": user})


@app.route("/api/auth/register", methods=["POST"])
def api_auth_register():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    email = (data.get("email") or "").strip()
    full_name = (data.get("full_name") or "").strip()
    password = data.get("password") or ""

    user, err = db.register_user(username=username, email=email, password=password, full_name=full_name)
    if err:
        db.log_auth_event(username, "register", _client_ip(), False, err)
        code = 503 if "MongoDB is not connected" in err else 400
        return jsonify({"status": "error", "message": err}), code

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["email"] = user["email"]
    session["full_name"] = user["full_name"]
    session["role"] = user["role"]
    db.log_auth_event(user["username"], "register", _client_ip(), True)

    return jsonify({"status": "success", "user": user}), 201


@app.route("/api/auth/logout", methods=["POST"])
def api_auth_logout():
    username = session.get("username", "")
    if username:
        db.log_auth_event(username, "logout", _client_ip(), True)
    session.clear()
    return jsonify({"status": "success"})


# ------------------------------------------------------------------
# Optimized MJPEG Video Stream
# ------------------------------------------------------------------
def generate_video_stream():
    """Yield pre-encoded JPEG frames only when a new frame arrives (zero busy loops)."""
    last_seq = -1
    while True:
        seq, frame_bytes = detector.wait_for_encoded_frame(last_seq, timeout=1.0)
        if frame_bytes is not None and seq != last_seq:
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )


@app.route("/video_feed")
@login_required
def video_feed():
    """Low-latency MJPEG stream with shared pre-encoded frames."""
    return Response(
        generate_video_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# Telemetry & MongoDB Status
# ------------------------------------------------------------------
@app.route("/api/detect/frame", methods=["POST"])
@login_required
def api_detect_frame():
    """Run ONNX/PyTorch detection on a single JPEG frame sent from the visitor's browser webcam."""
    raw_bytes = None
    if "frame" in request.files:
        raw_bytes = request.files["frame"].read()
    elif request.data:
        raw_bytes = request.data

    if not raw_bytes:
        return jsonify({"status": "error", "message": "Empty frame payload"}), 400

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"status": "error", "message": "Invalid image frame"}), 400

    username = session.get("username", "browser")
    result = detector.process_external_frame(frame, captured_by=username)
    return jsonify({"status": "success", **result})


@app.route("/api/telemetry")
@login_required
def api_telemetry():
    payload = detector.get_telemetry()
    payload["server_camera_enabled"] = SERVER_CAMERA_ENABLED
    return jsonify(payload)


@app.route("/api/db/status")
@login_required
def api_db_status():
    return jsonify(db.get_status())


# ------------------------------------------------------------------
# Outrage Incidents & WebP Images (MongoDB)
# ------------------------------------------------------------------
@app.route("/api/incidents")
@login_required
def api_incidents():
    threat_level = request.args.get("threat_level")
    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        limit = 50

    if db.ensure_connected():
        incidents, total = db.list_outrage_events(limit=limit, threat_level=threat_level)
        return jsonify({
            "total": total,
            "storage": "mongodb",
            "image_format": "webp",
            "incidents": incidents,
        })

    fallback = detector.get_fallback_incidents()
    return jsonify({
        "total": len(fallback),
        "storage": "offline-memory",
        "image_format": "webp",
        "incidents": fallback,
    })


@app.route("/api/incidents/image/<image_id>")
@login_required
def api_incident_image(image_id):
    """Serve an outrage snapshot stored in MongoDB as image/webp."""
    data, content_type, meta = db.get_outrage_image(image_id)
    if data is None:
        return jsonify({"status": "error", "message": "Image not found"}), 404

    return Response(
        data,
        mimetype=content_type or "image/webp",
        headers={
            "Cache-Control": "private, max-age=86400",
            "Content-Disposition": f'inline; filename="{meta.get("event_id", image_id)}.webp"',
        },
    )


@app.route("/api/incidents/<event_id>", methods=["DELETE"])
@login_required
def api_delete_incident(event_id):
    ok = db.delete_outrage_event(event_id)
    if ok:
        return jsonify({"status": "deleted", "event_id": event_id})
    return jsonify({"status": "error", "message": "Incident not found"}), 404


@app.route("/api/incidents/clear", methods=["POST"])
@login_required
def api_clear_incidents():
    deleted = db.clear_outrage_events()
    detector._fallback_incidents.clear()
    detector.session_incidents_logged = 0
    return jsonify({"status": "cleared", "deleted": deleted})


@app.route("/api/snapshot/manual", methods=["POST"])
@login_required
def api_manual_snapshot():
    username = session.get("username", "operator")
    incident = detector.capture_manual_snapshot(captured_by=username)
    if incident:
        return jsonify({"status": "success", "incident": incident})
    return jsonify({"status": "error", "message": "No frame available to capture"}), 400


# ------------------------------------------------------------------
# Settings & Stream Controls
# ------------------------------------------------------------------
@app.route("/api/settings", methods=["POST"])
@login_required
def api_update_settings():
    data = request.get_json(silent=True) or {}

    if "conf_threshold" in data:
        detector.conf_threshold = max(0.05, min(0.95, float(data["conf_threshold"])))
    if "iou_threshold" in data:
        detector.iou_threshold = max(0.05, min(0.95, float(data["iou_threshold"])))
    if "hud_enabled" in data:
        detector.hud_enabled = bool(data["hud_enabled"])
    if "draw_boxes" in data:
        detector.draw_boxes = bool(data["draw_boxes"])
    if "crowd_alert_enabled" in data:
        detector.crowd_alert_enabled = bool(data["crowd_alert_enabled"])
    if "crowd_threshold" in data:
        detector.crowd_threshold = max(1, min(50, int(data["crowd_threshold"])))
    if "auto_snapshot_enabled" in data:
        detector.auto_snapshot_enabled = bool(data["auto_snapshot_enabled"])
    if "custom_trigger_classes" in data and isinstance(data["custom_trigger_classes"], list):
        detector.custom_trigger_classes = [str(c).lower().strip() for c in data["custom_trigger_classes"]]

    # Optimization settings
    if "stream_width" in data:
        detector.stream_width = max(320, min(1280, int(data["stream_width"])))
    if "jpeg_quality" in data:
        detector.jpeg_quality = max(30, min(95, int(data["jpeg_quality"])))
    if "target_stream_fps" in data:
        detector.target_stream_fps = max(5, min(60, int(data["target_stream_fps"])))
    if "yolo_imgsz" in data:
        val = int(data["yolo_imgsz"])
        if val in (256, 320, 416, 480, 640):
            detector.yolo_imgsz = val
    if "yolo_frame_skip" in data:
        detector.yolo_frame_skip = max(1, min(10, int(data["yolo_frame_skip"])))
    if "enable_yolo" in data:
        detector.enable_yolo = bool(data["enable_yolo"])
    if "webp_quality" in data:
        q = max(20, min(100, int(data["webp_quality"])))
        detector.webp_quality = q
        db.webp_quality = q

    if "camera_zone" in data:
        zone = str(data["camera_zone"]).strip()
        if zone:
            detector.camera_zone = zone[:60]

    if "camera_index" in data:
        new_idx = int(data["camera_index"])
        if new_idx != detector.camera_index:
            detector.switch_camera(new_idx)

    return jsonify({"status": "success", "settings": detector.get_telemetry()})


@app.route("/api/stream/control", methods=["POST"])
@login_required
def api_stream_control():
    data = request.get_json(silent=True) or {}
    action = data.get("action")
    if action == "start":
        detector.start_camera()
        return jsonify({"status": "started"})
    if action == "stop":
        detector.stop_camera()
        return jsonify({"status": "stopped"})
    return jsonify({"error": "Unknown action"}), 400


# ------------------------------------------------------------------
# Model Management API
# ------------------------------------------------------------------
@app.route("/api/model/list")
@login_required
def api_model_list():
    models = []
    exts = (".onnx", ".pt")
    if os.path.exists(MODELS_DIR):
        for f in sorted(os.listdir(MODELS_DIR)):
            if f.lower().endswith(exts):
                kind = "ONNX Runtime" if f.endswith(".onnx") else "PyTorch"
                models.append({"name": f, "path": os.path.join(MODELS_DIR, f), "location": f"models/ ({kind})"})

    for f in sorted(os.listdir(BASE_DIR)):
        if f.lower().endswith(exts) and not any(m["name"] == f for m in models):
            kind = "ONNX Runtime" if f.endswith(".onnx") else "PyTorch"
            models.append({"name": f, "path": os.path.join(BASE_DIR, f), "location": f"Root ({kind})"})

    return jsonify({
        "current_model": detector.model_name,
        "current_path": detector.model_path,
        "runtime": detector.runtime,
        "model_type": detector.model_type,
        "available_models": models,
    })


@app.route("/api/model/load", methods=["POST"])
@login_required
def api_load_model():
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    if not path:
        return jsonify({"status": "error", "message": "Model path required"}), 400

    success = detector.load_model(path)
    if success:
        return jsonify({
            "status": "success",
            "model_name": detector.model_name,
            "model_type": detector.model_type,
            "classes": detector.model_classes,
        })
    return jsonify({"status": "error", "message": f"Could not load {path}"}), 500


@app.route("/api/model/upload", methods=["POST"])
@login_required
def api_upload_model():
    if "model_file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    file = request.files["model_file"]
    if not file.filename:
        return jsonify({"status": "error", "message": "No file selected"}), 400
    if not file.filename.lower().endswith((".onnx", ".pt")):
        return jsonify({"status": "error", "message": "File must have .onnx or .pt extension"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(MODELS_DIR, filename)
    file.save(save_path)

    success = detector.load_model(save_path)
    return jsonify({
        "status": "success" if success else "uploaded_but_load_failed",
        "filename": filename,
        "model_name": detector.model_name,
        "classes": detector.model_classes,
    })


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.environ.get("PORT", 5000))
    print("\n==========================================================")
    print("  CAMPUS SURVEILLANCE & OUTRAGE DETECTION SYSTEM")
    print(f"  Dashboard:   http://localhost:{port}")
    print(f"  Login Page:  http://localhost:{port}/login")
    print(f"  MongoDB:     {'CONNECTED' if db.is_connected else 'OFFLINE'} ({db.db_name})")
    print("==========================================================\n")
    app.run(host=host, port=port, debug=False, threaded=True)
