import os
import re
import time
import uuid
import threading
from datetime import datetime, timezone

import cv2
import numpy as np
from bson import Binary, ObjectId
from dotenv import load_dotenv
from pymongo import MongoClient, DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import certifi
except ImportError:
    certifi = None

# Load environment variables from .env if present
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _mask_mongo_uri(uri: str) -> str:
    """Hide credentials when displaying MongoDB URI in the UI."""
    return re.sub(r"://([^:@/]+):([^@/]+)@", r"://\1:***@", uri)


def encode_frame_to_webp(frame: np.ndarray, quality: int = 75, max_width: int = 960):
    """Encode an OpenCV BGR frame to compact WebP bytes.

    Returns:
        tuple[bytes, int, int]: (webp_bytes, width, height)
    """
    if frame is None or frame.size == 0:
        raise ValueError("Cannot encode empty frame to WebP")

    h, w = frame.shape[:2]
    out_frame = frame
    if max_width and w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        out_frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        h, w = out_frame.shape[:2]

    q = max(1, min(100, int(quality)))
    ok, buf = cv2.imencode(".webp", out_frame, [int(cv2.IMWRITE_WEBP_QUALITY), q])
    if not ok:
        raise RuntimeError("OpenCV failed to encode frame as WebP")
    return buf.tobytes(), w, h


class MongoDatabase:
    """Handles MongoDB connection, authentication, WebP image storage, and outrage event logs."""

    def __init__(self, uri: str = None, db_name: str = None):
        raw_uri = uri if uri is not None else os.environ.get("MONGO_URI", "")
        raw_db = db_name if db_name is not None else os.environ.get("MONGO_DB_NAME", "campus_surveillance")
        self.uri = raw_uri.strip().strip('"').strip("'")
        self.db_name = raw_db.strip().strip('"').strip("'") or "campus_surveillance"
        self.is_hosted = self.uri.startswith("mongodb+srv://") or ("mongodb.net" in self.uri)
        self.webp_quality = int(os.environ.get("WEBP_QUALITY", "75"))
        self.webp_max_width = int(os.environ.get("WEBP_MAX_WIDTH", "960"))

        self._lock = threading.Lock()
        self.client = None
        self.db = None
        self.users = None
        self.events = None
        self.images = None
        self.auth_logs = None

        self.is_connected = False
        self.last_error = ""
        self._last_connect_attempt = 0.0
        self._reconnect_interval = 5.0

        self.connect(force=True)

    def _build_client_kwargs(self) -> dict:
        """Build MongoClient options tuned for local or hosted Atlas/TLS deployments."""
        use_tls = (
            self.uri.startswith("mongodb+srv://")
            or "tls=true" in self.uri.lower()
            or "ssl=true" in self.uri.lower()
            or "mongodb.net" in self.uri.lower()
        )
        timeout_ms = 8000 if self.is_hosted or use_tls else 2500
        kwargs = {
            "serverSelectionTimeoutMS": timeout_ms,
            "connectTimeoutMS": timeout_ms,
            "socketTimeoutMS": 15000 if self.is_hosted or use_tls else 5000,
            "retryWrites": True,
        }
        if use_tls and certifi is not None:
            kwargs["tlsCAFile"] = certifi.where()
        return kwargs

    def connect(self, force: bool = False) -> bool:
        """Connect to MongoDB (local or hosted Atlas) and ensure indexes + initial admin user."""
        with self._lock:
            now = time.monotonic()
            if self.is_connected and not force:
                return True
            if not force and (now - self._last_connect_attempt) < self._reconnect_interval:
                return self.is_connected

            self._last_connect_attempt = now
            if not self.uri:
                self.is_connected = False
                self.last_error = "MONGO_URI is not set in .env"
                print("[MongoDB] MONGO_URI is not set in .env")
                return False

            try:
                client = MongoClient(self.uri, **self._build_client_kwargs())
                client.admin.command("ping")

                self.client = client
                self.db = client[self.db_name]
                self.users = self.db["users"]
                self.events = self.db["outrage_events"]
                self.images = self.db["outrage_images"]
                self.auth_logs = self.db["auth_logs"]

                self._ensure_indexes()
                self._ensure_default_admin()

                self.is_connected = True
                self.last_error = ""
                mode = "Hosted/Atlas" if self.is_hosted else "Local"
                print(f"[MongoDB] Connected ({mode}) to '{self.db_name}' ({_mask_mongo_uri(self.uri)})")
                return True
            except Exception as e:
                self.is_connected = False
                self.last_error = str(e)
                print(f"[MongoDB] Connection unavailable: {e}")
                return False

    def ensure_connected(self) -> bool:
        """Quick check with throttled reconnect if disconnected."""
        if self.is_connected:
            return True
        return self.connect(force=False)

    def _ensure_indexes(self):
        self.users.create_index("username", unique=True)
        self.users.create_index("email", unique=True)
        self.events.create_index([("timestamp_dt", DESCENDING)])
        self.events.create_index("event_id", unique=True)
        self.events.create_index("threat_level")
        self.events.create_index("camera_id")
        self.images.create_index("event_id")
        self.images.create_index([("created_at", DESCENDING)])
        self.auth_logs.create_index([("timestamp_dt", DESCENDING)])

    def _ensure_default_admin(self):
        """Seed an initial admin user only when the users collection is empty and .env credentials are set."""
        if self.users.count_documents({}) > 0:
            return

        admin_username = os.environ.get("ADMIN_USERNAME", "").strip().lower()
        admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
        admin_password = os.environ.get("ADMIN_PASSWORD", "").strip()

        if not (admin_username and admin_email and admin_password):
            print("[MongoDB] No initial admin credentials in .env; create an account on /login.")
            return

        if "change-me" in admin_password or len(admin_password) < 6:
            print("[MongoDB] ADMIN_PASSWORD in .env is a placeholder or too short (min 6 chars); skipping admin seed.")
            return

        doc = {
            "username": admin_username,
            "email": admin_email,
            "full_name": "Campus Security Admin",
            "role": "admin",
            "password_hash": generate_password_hash(admin_password),
            "created_at": datetime.now(timezone.utc),
            "last_login": None,
        }
        try:
            self.users.insert_one(doc)
            print(f"[MongoDB] Seeded initial admin account '{admin_username}'")
        except DuplicateKeyError:
            pass

    # ------------------------------------------------------------------
    # Authentication & Users
    # ------------------------------------------------------------------
    def _serialize_user(self, doc: dict) -> dict:
        if not doc:
            return None
        return {
            "id": str(doc["_id"]),
            "username": doc["username"],
            "email": doc["email"],
            "full_name": doc.get("full_name", doc["username"]),
            "role": doc.get("role", "operator"),
            "created_at": doc["created_at"].isoformat() if doc.get("created_at") else None,
            "last_login": doc["last_login"].isoformat() if doc.get("last_login") else None,
        }

    def register_user(self, username: str, email: str, password: str, full_name: str = "", role: str = "operator"):
        """Register a new user in MongoDB with a salted password hash."""
        if not self.ensure_connected():
            return None, "MongoDB is not connected. Please start MongoDB and try again."

        username_clean = (username or "").strip().lower()
        email_clean = (email or "").strip().lower()
        full_name_clean = (full_name or "").strip() or username_clean

        if len(username_clean) < 3 or not re.match(r"^[a-z0-9_.-]+$", username_clean):
            return None, "Username must be at least 3 characters (letters, numbers, ., _, -)."
        if not EMAIL_RE.match(email_clean):
            return None, "Please enter a valid email address."
        if not password or len(password) < 6:
            return None, "Password must be at least 6 characters long."

        doc = {
            "username": username_clean,
            "email": email_clean,
            "full_name": full_name_clean,
            "role": role if role in ("admin", "operator") else "operator",
            "password_hash": generate_password_hash(password),
            "created_at": datetime.now(timezone.utc),
            "last_login": None,
        }
        try:
            res = self.users.insert_one(doc)
            doc["_id"] = res.inserted_id
            return self._serialize_user(doc), None
        except DuplicateKeyError:
            return None, "An account with that username or email already exists."
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return None, "Database error while creating account."

    def authenticate_user(self, identifier: str, password: str):
        """Authenticate a user by username or email."""
        if not self.ensure_connected():
            return None, "MongoDB is not connected. Please start MongoDB and try again."

        ident = (identifier or "").strip().lower()
        if not ident or not password:
            return None, "Username/email and password are required."

        try:
            user_doc = self.users.find_one({"$or": [{"username": ident}, {"email": ident}]})
            if not user_doc or not check_password_hash(user_doc.get("password_hash", ""), password):
                return None, "Invalid credentials."

            now = datetime.now(timezone.utc)
            self.users.update_one({"_id": user_doc["_id"]}, {"$set": {"last_login": now}})
            user_doc["last_login"] = now
            return self._serialize_user(user_doc), None
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return None, "Database error during authentication."

    def get_user_by_id(self, user_id: str):
        if not user_id or not self.ensure_connected():
            return None
        try:
            oid = ObjectId(user_id)
            doc = self.users.find_one({"_id": oid})
            return self._serialize_user(doc) if doc else None
        except Exception:
            return None

    def log_auth_event(self, username: str, action: str, ip_address: str = "", success: bool = True, detail: str = ""):
        if not self.ensure_connected():
            return
        try:
            self.auth_logs.insert_one({
                "username": (username or "").strip().lower(),
                "action": action,
                "ip_address": ip_address,
                "success": bool(success),
                "detail": detail,
                "timestamp_dt": datetime.now(timezone.utc),
            })
        except PyMongoError as e:
            self._handle_mongo_error(e)

    # ------------------------------------------------------------------
    # Outrage Event Logs + WebP Image Storage
    # ------------------------------------------------------------------
    def _serialize_event(self, doc: dict) -> dict:
        if not doc:
            return None
        image_id = str(doc["image_id"]) if doc.get("image_id") else None
        ts_dt = doc.get("timestamp_dt")
        return {
            "id": doc.get("event_id") or str(doc["_id"]),
            "event_id": doc.get("event_id") or str(doc["_id"]),
            "timestamp": doc.get("timestamp") or (ts_dt.strftime("%Y-%m-%d %H:%M:%S") if ts_dt else ""),
            "threat_level": doc.get("threat_level", "HIGH"),
            "details": doc.get("reason", "Outrage Anomaly"),
            "reason": doc.get("reason", "Outrage Anomaly"),
            "detections": doc.get("detections", []),
            "person_count": doc.get("person_count", 0),
            "camera_id": doc.get("camera_id", "CAM-01"),
            "zone": doc.get("zone", "Campus Main Zone"),
            "model_name": doc.get("model_name", ""),
            "captured_by": doc.get("captured_by", "AUTO"),
            "image_id": image_id,
            "image_format": doc.get("image_format", "webp"),
            "image_size_kb": round((doc.get("image_size_bytes", 0)) / 1024.0, 1),
            "image_width": doc.get("image_width"),
            "image_height": doc.get("image_height"),
            "url": f"/api/incidents/image/{image_id}" if image_id else "",
            "storage": "mongodb",
        }

    def save_outrage_event(
        self,
        frame: np.ndarray,
        detections: list,
        reason: str,
        threat_level: str = "HIGH",
        camera_id: str = "CAM-01",
        zone: str = "Campus Main Zone",
        model_name: str = "",
        person_count: int = 0,
        captured_by: str = "AUTO",
        webp_quality: int = None,
    ):
        """Encode frame to WebP and store both the image and outrage event log in MongoDB."""
        if not self.ensure_connected():
            return None

        quality = self.webp_quality if webp_quality is None else webp_quality
        try:
            webp_bytes, width, height = encode_frame_to_webp(
                frame,
                quality=quality,
                max_width=self.webp_max_width,
            )
        except Exception as e:
            print(f"[MongoDB] WebP encoding failed: {e}")
            return None

        now_utc = datetime.now(timezone.utc)
        now_local_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        event_id = f"EVT-{now_utc.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

        try:
            image_doc = {
                "event_id": event_id,
                "content_type": "image/webp",
                "format": "webp",
                "quality": int(quality),
                "width": width,
                "height": height,
                "size_bytes": len(webp_bytes),
                "data": Binary(webp_bytes),
                "created_at": now_utc,
            }
            img_res = self.images.insert_one(image_doc)

            event_doc = {
                "event_id": event_id,
                "timestamp": now_local_str,
                "timestamp_dt": now_utc,
                "threat_level": threat_level,
                "reason": reason or "Outrage Anomaly",
                "detections": detections or [],
                "person_count": int(person_count),
                "camera_id": camera_id,
                "zone": zone,
                "model_name": model_name,
                "captured_by": captured_by,
                "image_id": img_res.inserted_id,
                "image_format": "webp",
                "image_size_bytes": len(webp_bytes),
                "image_width": width,
                "image_height": height,
            }
            evt_res = self.events.insert_one(event_doc)
            event_doc["_id"] = evt_res.inserted_id
            print(
                f"[MongoDB] Saved outrage event {event_id} with WebP image "
                f"({len(webp_bytes)/1024:.1f} KB, {width}x{height})"
            )
            return self._serialize_event(event_doc)
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return None

    def list_outrage_events(self, limit: int = 50, threat_level: str = None):
        """Return recent outrage events from MongoDB."""
        if not self.ensure_connected():
            return [], 0
        try:
            query = {}
            if threat_level and threat_level.upper() in ("CRITICAL", "HIGH", "INFO"):
                query["threat_level"] = threat_level.upper()

            total = self.events.count_documents(query)
            cursor = (
                self.events.find(query)
                .sort("timestamp_dt", DESCENDING)
                .limit(max(1, min(200, int(limit))))
            )
            return [self._serialize_event(doc) for doc in cursor], total
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return [], 0

    def get_outrage_image(self, image_id: str):
        """Fetch raw WebP bytes and metadata for an image ID."""
        if not self.ensure_connected():
            return None, None, None
        try:
            oid = ObjectId(image_id)
            doc = self.images.find_one({"_id": oid})
            if not doc:
                return None, None, None
            return bytes(doc["data"]), doc.get("content_type", "image/webp"), {
                "event_id": doc.get("event_id"),
                "size_bytes": doc.get("size_bytes", 0),
                "width": doc.get("width"),
                "height": doc.get("height"),
            }
        except Exception:
            return None, None, None

    def delete_outrage_event(self, event_id: str) -> bool:
        """Delete an outrage event log and its linked WebP image."""
        if not self.ensure_connected():
            return False
        try:
            event_doc = self.events.find_one({"event_id": event_id})
            if not event_doc:
                return False
            if event_doc.get("image_id"):
                self.images.delete_one({"_id": event_doc["image_id"]})
            self.events.delete_one({"_id": event_doc["_id"]})
            return True
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return False

    def clear_outrage_events(self) -> int:
        """Clear all outrage event logs and their stored WebP images."""
        if not self.ensure_connected():
            return 0
        try:
            res = self.events.delete_many({})
            self.images.delete_many({})
            return res.deleted_count
        except PyMongoError as e:
            self._handle_mongo_error(e)
            return 0

    def get_status(self) -> dict:
        """Return MongoDB connectivity and WebP storage metrics."""
        status = {
            "connected": self.is_connected,
            "connection_type": "hosted" if self.is_hosted else "local",
            "db_name": self.db_name,
            "uri": _mask_mongo_uri(self.uri),
            "error": "" if self.is_connected else self.last_error,
            "users_count": 0,
            "events_count": 0,
            "images_count": 0,
            "storage_kb": 0.0,
            "image_format": "WEBP",
            "webp_quality": self.webp_quality,
        }
        if not self.ensure_connected():
            return status

        try:
            status["users_count"] = self.users.count_documents({})
            status["events_count"] = self.events.count_documents({})
            status["images_count"] = self.images.count_documents({})

            agg = list(
                self.images.aggregate([
                    {"$group": {"_id": None, "total_bytes": {"$sum": "$size_bytes"}}}
                ])
            )
            total_bytes = agg[0]["total_bytes"] if agg else 0
            status["storage_kb"] = round(total_bytes / 1024.0, 1)
            status["connected"] = True
            status["error"] = ""
        except PyMongoError as e:
            self._handle_mongo_error(e)
            status["connected"] = False
            status["error"] = str(e)
        return status

    def _handle_mongo_error(self, error: Exception):
        self.last_error = str(error)
        self.is_connected = False
        print(f"[MongoDB] Operation error: {error}")
