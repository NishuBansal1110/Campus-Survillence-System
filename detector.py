import json
import os
import cv2
import time
import math
import queue
import threading
from datetime import datetime

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".ultralytics"))

_OPTIMAL_THREADS = min(4, max(1, (os.cpu_count() or 2) // 2))

# Optional lightweight ONNX Runtime (preferred for free-tier hosting)
try:
    import onnxruntime as ort
except ImportError:
    ort = None

# Optional PyTorch fallback (only needed locally if .onnx models aren't exported yet)
try:
    import torch
    import torch.nn as nn
    try:
        torch.set_num_threads(_OPTIMAL_THREADS)
    except Exception:
        pass
except ImportError:
    torch = None
    nn = None

# Optional Ultralytics fallback (only needed locally for .pt YOLO models)
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


if nn is not None:
    def double_conv(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    class PyTorchOutrageUNet(nn.Module):
        """Custom 4-channel PyTorch Outrage & Anomaly Detection U-Net architecture."""

        def __init__(self):
            super().__init__()
            self.e1 = double_conv(4, 16)
            self.e2 = double_conv(16, 32)
            self.e3 = double_conv(32, 64)
            self.e4 = double_conv(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.d3 = double_conv(128 + 64, 64)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.d2 = double_conv(64 + 32, 32)
            self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.d1 = double_conv(32 + 16, 16)
            self.out = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            x1 = self.e1(x)
            x2 = self.e2(self.pool(x1))
            x3 = self.e3(self.pool(x2))
            x4 = self.e4(self.pool(x3))
            d3 = self.d3(torch.cat([self.up3(x4), x3], dim=1))
            d2 = self.d2(torch.cat([self.up2(d3), x2], dim=1))
            d1 = self.d1(torch.cat([self.up1(d2), x1], dim=1))
            return torch.sigmoid(self.out(d1))
else:
    PyTorchOutrageUNet = None


def _make_ort_session(onnx_path: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _OPTIMAL_THREADS
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _letterbox(img: np.ndarray, new_size: int = 416, color=(114, 114, 114)):
    """Resize image with unchanged aspect ratio using padding (matches Ultralytics)."""
    h, w = img.shape[:2]
    scale = min(new_size / float(h), new_size / float(w))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - nw) / 2.0
    pad_h = (new_size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def _load_yolo_class_names(onnx_path: str) -> dict:
    """Load class names map saved alongside exported YOLOv8 ONNX model."""
    stem = os.path.splitext(onnx_path)[0]
    for cand in (f"{stem}_classes.json", os.path.join(MODELS_DIR, "yolov8n_classes.json")):
        if os.path.isfile(cand):
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return {int(k): str(v) for k, v in data.items()}
            except Exception:
                pass
    return {0: "person"}


class CampusSurveillanceDetector:
    """Lightweight campus surveillance & outrage detector (ONNX Runtime preferred, PyTorch optional).

    Supports both:
      1. Server webcam mode (multi-threaded capture + single-encode MJPEG broadcast)
      2. Browser webcam mode (POST /api/detect/frame for cloud free tiers with no local camera)
    """

    def __init__(self, model_path=None, camera_index=0, db=None):
        self.db = db
        self.camera_index = camera_index
        self.video_source = camera_index
        self.camera_id = f"CAM-{camera_index + 1:02d}"
        self.camera_zone = "Campus Main Gate - Sector A"
        self.cap = None
        self.camera_connected = False
        self.is_running = False
        self.lock = threading.RLock()

        # Detection configuration
        self.conf_threshold = 0.65
        self.iou_threshold = 0.45
        self.hud_enabled = True
        self.draw_boxes = True
        self.crowd_alert_enabled = True
        self.crowd_threshold = 3
        self.auto_snapshot_enabled = True
        self.last_snapshot_time = 0.0
        self.snapshot_cooldown = 4.0

        # Video & inference optimization settings
        self.stream_width = 960
        self.jpeg_quality = 72
        self.target_stream_fps = 25
        self.yolo_imgsz = 416
        self.yolo_frame_skip = 2
        self.enable_yolo = True
        self.webp_quality = int(os.environ.get("WEBP_QUALITY", "75"))

        # Custom user-defined outrage trigger classes (lowercase)
        self.custom_trigger_classes = []

        # Performance & state metrics
        self.stream_fps = 0.0
        self.inference_fps = 0.0
        self.latency_ms = 0.0
        self.frame_width = 0
        self.frame_height = 0
        self.encoded_frame_kb = 0.0
        self.frame_count = 0
        self.inference_count = 0
        self.yolo_cycle = 0
        self.last_browser_frame_ts = 0.0

        self.threat_active = False
        self.current_threat_count = 0
        self.current_threat_reason = "No active threats"
        self.current_detections = []
        self.current_person_count = 0
        self._last_yolo_detections = []
        self._last_yolo_person_count = 0

        # Fallback in-memory event ring buffer (only if MongoDB is temporarily offline)
        self._fallback_incidents = []
        self.session_incidents_logged = 0

        # Synchronization primitives for server-camera pipeline
        self._raw_lock = threading.Lock()
        self._latest_raw_frame = None
        self._latest_raw_seq = 0
        self._new_raw_event = threading.Event()

        self._state_lock = threading.Lock()
        self._latest_annotated_frame = None
        self._latest_jpeg_bytes = None
        self._frame_seq = 0
        self._frame_cond = threading.Condition()

        # Async WebP + MongoDB snapshot queue
        self._snapshot_queue = queue.Queue(maxsize=4)
        self._snapshot_thread = None
        self._snapshot_worker_running = True

        # Temporal diff buffer for 4-channel Outrage U-Net
        self.prev_gray_frame = None

        # Runtime state
        self.runtime = "none"      # "onnxruntime" | "pytorch" | "none"
        self.model_type = "none"   # "outrage_unet" | "yolov8"
        self.model_path = None
        self.model_name = "Not Loaded"
        self.model_classes = []

        # ONNX sessions
        self.outrage_ort = None
        self.outrage_ort_input = None
        self.yolo_ort = None
        self.yolo_ort_input = None
        self.yolo_ort_size = 416
        self.yolo_ort_names = {}

        # Optional PyTorch / Ultralytics handles
        self.pytorch_model = None
        self.yolo_model = None

        # Load best available model (prefers ONNX for low RAM & fast CPU!)
        self.load_model(model_path)
        if self.yolo_ort is None and self.yolo_model is None:
            self._init_companion_yolo()

        self._capture_thread = None
        self._inference_thread = None
        self._start_snapshot_worker()

    # ------------------------------------------------------------------
    # Model discovery & loading (ONNX first, PyTorch optional fallback)
    # ------------------------------------------------------------------
    def _init_companion_yolo(self):
        """Initialize companion YOLOv8 model (ONNX preferred, .pt fallback)."""
        if ort is not None:
            for cand in (
                os.path.join(MODELS_DIR, "yolov8n.onnx"),
                os.path.join(BASE_DIR, "yolov8n.onnx"),
            ):
                if os.path.isfile(cand):
                    try:
                        sess = _make_ort_session(cand)
                        inp = sess.get_inputs()[0]
                        shape = inp.shape
                        sz = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 416
                        self.yolo_ort = sess
                        self.yolo_ort_input = inp.name
                        self.yolo_ort_size = sz
                        self.yolo_ort_names = _load_yolo_class_names(cand)
                        self.yolo_imgsz = sz
                        # Warmup
                        sess.run(None, {inp.name: np.zeros((1, 3, sz, sz), dtype=np.float32)})
                        print(f"[Detector] Companion YOLOv8 ONNX loaded ({cand}, imgsz={sz})")
                        return
                    except Exception as e:
                        print(f"[Detector] Companion YOLOv8 ONNX error ({cand}): {e}")

        if YOLO is not None:
            for cand in (
                os.path.join(MODELS_DIR, "yolov8n.pt"),
                os.path.join(BASE_DIR, "yolov8n.pt"),
            ):
                if os.path.isfile(cand):
                    try:
                        ym = YOLO(cand)
                        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
                        if torch is not None:
                            with torch.inference_mode():
                                ym.predict(dummy, imgsz=self.yolo_imgsz, verbose=False)
                        self.yolo_model = ym
                        print(f"[Detector] Companion YOLOv8 PyTorch loaded ({cand})")
                        return
                    except Exception as e:
                        print(f"[Detector] Companion YOLOv8 init error ({cand}): {e}")

    def find_best_model_path(self, user_path=None):
        """Prefer lightweight .onnx weights, falling back to .pt only when available."""
        if user_path and os.path.isfile(user_path):
            return user_path

        candidates = []
        if ort is not None:
            candidates.extend([
                os.path.join(MODELS_DIR, "best.onnx"),
                os.path.join(BASE_DIR, "best.onnx"),
                os.path.join(MODELS_DIR, "yolov8n.onnx"),
                os.path.join(BASE_DIR, "yolov8n.onnx"),
            ])
        if torch is not None:
            candidates.extend([
                os.path.join(MODELS_DIR, "best.pt"),
                os.path.join(BASE_DIR, "best.pt"),
                os.path.join(MODELS_DIR, "outrage_yolov8n.pt"),
                os.path.join(MODELS_DIR, "yolov8n.pt"),
                os.path.join(BASE_DIR, "yolov8n.pt"),
            ])
        for cand in candidates:
            if os.path.isfile(cand):
                return cand
        return ""

    def load_model(self, path=None):
        """Load ONNX Runtime model (free-tier friendly) or PyTorch/YOLO model."""
        target_path = self.find_best_model_path(path)
        if not target_path:
            print("[Detector] No compatible model weights found.")
            return False

        print(f"[Detector] Loading model from: {target_path}")
        ext = os.path.splitext(target_path)[1].lower()

        with self.lock:
            self._last_yolo_detections = []
            self._last_yolo_person_count = 0
            self.prev_gray_frame = None

            # 1. ONNX Runtime path (zero PyTorch required)
            if ext == ".onnx" and ort is not None:
                try:
                    sess = _make_ort_session(target_path)
                    inp = sess.get_inputs()[0]
                    in_shape = inp.shape  # e.g. [1, 4, 256, 256] or [1, 3, 416, 416]
                    channels = in_shape[1] if len(in_shape) == 4 and isinstance(in_shape[1], int) else 3

                    if channels == 4:
                        # Custom 4-channel Outrage U-Net ONNX
                        sess.run(None, {inp.name: np.zeros((1, 4, 256, 256), dtype=np.float32)})
                        self.outrage_ort = sess
                        self.outrage_ort_input = inp.name
                        self.pytorch_model = None
                        self.runtime = "onnxruntime"
                        self.model_type = "outrage_unet"
                        self.model_path = target_path
                        self.model_name = f"Outrage Net ONNX ({os.path.basename(target_path)})"
                        self.model_classes = ["Outrage / Brawl", "Violence Anomaly", "Hostile Motion"]
                        print("[Detector] Outrage U-Net ONNX model loaded and warmed up!")
                        return True
                    else:
                        # YOLOv8 ONNX
                        sz = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 416
                        sess.run(None, {inp.name: np.zeros((1, 3, sz, sz), dtype=np.float32)})
                        self.outrage_ort = None
                        self.pytorch_model = None
                        self.yolo_ort = sess
                        self.yolo_ort_input = inp.name
                        self.yolo_ort_size = sz
                        self.yolo_ort_names = _load_yolo_class_names(target_path)
                        self.yolo_imgsz = sz
                        self.runtime = "onnxruntime"
                        self.model_type = "yolov8"
                        self.model_path = target_path
                        self.model_name = f"YOLOv8 ONNX ({os.path.basename(target_path)})"
                        self.model_classes = list(self.yolo_ort_names.values())
                        print(f"[Detector] YOLOv8 ONNX loaded ({len(self.model_classes)} classes, imgsz={sz}).")
                        return True
                except Exception as e:
                    print(f"[Detector] Error loading ONNX model {target_path}: {e}")
                    return False

            # 2. Optional PyTorch custom Outrage U-Net (.pt)
            if ext == ".pt" and torch is not None and PyTorchOutrageUNet is not None:
                try:
                    ckpt = torch.load(target_path, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict) and "e1.0.weight" in ckpt:
                        model = PyTorchOutrageUNet()
                        model.load_state_dict(ckpt)
                        model.eval()
                        with torch.inference_mode():
                            model(torch.zeros(1, 4, 256, 256))
                        self.outrage_ort = None
                        self.pytorch_model = model
                        self.runtime = "pytorch"
                        self.model_type = "outrage_unet"
                        self.model_path = target_path
                        self.model_name = f"PyTorch Outrage Net ({os.path.basename(target_path)})"
                        self.model_classes = ["Outrage / Brawl", "Violence Anomaly", "Hostile Motion"]
                        print("[Detector] PyTorch Outrage Model loaded and warmed up!")
                        return True
                except Exception as e:
                    print(f"[Detector] Check for custom PyTorch weights failed: {e}")

            # 3. Optional Ultralytics YOLOv8 (.pt)
            if ext == ".pt" and YOLO is not None:
                try:
                    ym = YOLO(target_path)
                    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
                    if torch is not None:
                        with torch.inference_mode():
                            ym.predict(dummy, imgsz=self.yolo_imgsz, verbose=False)
                    self.outrage_ort = None
                    self.pytorch_model = None
                    self.yolo_ort = None
                    self.yolo_model = ym
                    self.runtime = "pytorch"
                    self.model_type = "yolov8"
                    self.model_path = target_path
                    self.model_name = os.path.basename(target_path)
                    self.model_classes = list(ym.names.values()) if getattr(ym, "names", None) else []
                    print(f"[Detector] YOLOv8 PyTorch loaded: {self.model_name} ({len(self.model_classes)} classes).")
                    return True
                except Exception as e:
                    print(f"[Detector] Error loading YOLOv8 {target_path}: {e}")

        return False

    def is_outrage_class(self, class_name: str) -> bool:
        """Determine if a detected label indicates an outrage / security threat."""
        name_lower = class_name.lower().strip()
        if self.custom_trigger_classes:
            if name_lower in [c.lower().strip() for c in self.custom_trigger_classes]:
                return True

        outrage_keywords = (
            "outrage", "fight", "riot", "violenc", "weapon", "knife", "gun",
            "pistol", "assault", "punch", "brawl", "clash", "fire", "attack",
            "threat", "smoke", "aggression", "danger", "incident", "mob", "trouble",
        )
        return any(kw in name_lower for kw in outrage_keywords)

    # ------------------------------------------------------------------
    # Camera lifecycle (local / server webcam mode)
    # ------------------------------------------------------------------
    def _open_camera(self):
        print(f"[Detector] Initializing camera source: {self.video_source}")
        cap = None
        if isinstance(self.video_source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.video_source, cv2.CAP_DSHOW)

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(self.video_source)

        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            cap.set(cv2.CAP_PROP_FPS, 30)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            self.camera_connected = True
            print(f"[Detector] Camera connected on device #{self.video_source}")
            return cap

        if cap is not None:
            cap.release()
        self.camera_connected = False
        print(f"[Detector] Camera #{self.video_source} unavailable. Standby / Browser Webcam ready.")
        return None

    def start_camera(self, camera_index=None):
        with self.lock:
            if camera_index is not None:
                self.camera_index = int(camera_index)
                self.video_source = self.camera_index
                self.camera_id = f"CAM-{self.camera_index + 1:02d}"

            if self.is_running:
                return True

            self.is_running = True
            self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="CaptureThread")
            self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True, name="InferenceThread")
            self._capture_thread.start()
            self._inference_thread.start()
            return True

    def stop_camera(self):
        with self.lock:
            if not self.is_running:
                return
            self.is_running = False
            self._new_raw_event.set()
            with self._frame_cond:
                self._frame_cond.notify_all()

            ct = self._capture_thread
            it = self._inference_thread
            self._capture_thread = None
            self._inference_thread = None

        if ct and ct.is_alive() and ct is not threading.current_thread():
            ct.join(timeout=2.0)
        if it and it.is_alive() and it is not threading.current_thread():
            it.join(timeout=2.0)

        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.camera_connected = False
        print("[Detector] Camera capture stopped.")

    def switch_camera(self, camera_index: int):
        new_idx = int(camera_index)
        if new_idx == self.camera_index and self.is_running:
            return
        self.stop_camera()
        self.start_camera(new_idx)

    # ------------------------------------------------------------------
    # Standby frame & rendering
    # ------------------------------------------------------------------
    def _generate_standby_frame(self, t: float) -> np.ndarray:
        h, w = 540, 960
        frame = np.full((h, w, 3), (16, 20, 28), dtype=np.uint8)
        for y in range(0, h, 60):
            cv2.line(frame, (0, y), (w, y), (26, 34, 46), 1)
        for x in range(0, w, 60):
            cv2.line(frame, (x, 0), (x, h), (26, 34, 46), 1)

        scan_y = int((t * 90) % h)
        cv2.line(frame, (0, scan_y), (w, scan_y), (40, 95, 120), 1)

        pulse = (math.sin(t * 2.5) + 1) * 0.5
        color = (int(120 + pulse * 120), int(185 + pulse * 60), 255)
        cv2.rectangle(frame, (170, 212), (790, 326), (18, 24, 36), -1)
        cv2.rectangle(frame, (170, 212), (790, 326), (55, 110, 145), 1)
        cv2.putText(
            frame,
            "SERVER CAMERA STANDBY  //  NO LOCAL WEBCAM",
            (225, 256),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Switch to 'Browser Webcam' to stream directly from your device",
            (215, 294),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (155, 170, 185),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _draw_overlays(self, frame: np.ndarray, detections: list, threat_active: bool, threat_reason: str):
        h, w = frame.shape[:2]

        if self.draw_boxes and detections:
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                cls_name = det["class"]
                conf_pct = det["confidence"]
                is_outrage = det.get("is_outrage", False)

                if is_outrage:
                    box_color = (50, 45, 245)
                    label_bg = (35, 30, 200)
                    label_txt = f"! OUTRAGE: {cls_name.upper()} {conf_pct:.0f}%"
                    th = 3
                else:
                    box_color = (225, 190, 35)
                    label_bg = (165, 130, 20)
                    label_txt = f"{cls_name} {conf_pct:.0f}%"
                    th = 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, th)
                (lw, lh), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                top = max(0, y1 - lh - 8)
                cv2.rectangle(frame, (x1, top), (x1 + lw + 10, max(lh + 8, y1)), label_bg, -1)
                cv2.putText(
                    frame,
                    label_txt,
                    (x1 + 5, max(lh + 3, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        if not self.hud_enabled:
            return

        cyan = (240, 220, 40)
        green = (80, 220, 120)
        red = (65, 50, 255)
        white = (240, 245, 250)

        cv2.rectangle(frame, (0, 0), (w, 32), (12, 16, 24), -1)
        cv2.line(frame, (0, 32), (w, 32), (38, 52, 70), 1)
        rec_color = (50, 50, 255) if (self.camera_connected or time.time() - self.last_browser_frame_ts < 3.0) else (40, 175, 255)
        cv2.circle(frame, (18, 16), 5, rec_color, -1)
        cam_label = "LIVE" if rec_color == (50, 50, 255) else "STANDBY"
        cv2.putText(frame, cam_label, (30, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, white, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{self.camera_id} | {self.camera_zone}", (100, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 205, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{w}x{h}  AI:{self.inference_fps:.1f}fps  {self.runtime.upper()}", (w - 430, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.39, cyan, 1, cv2.LINE_AA)
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (w - 160, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (175, 190, 205), 1, cv2.LINE_AA)

        cv2.rectangle(frame, (0, h - 28), (w, h), (12, 16, 24), -1)
        cv2.line(frame, (0, h - 28), (w, h - 28), (38, 52, 70), 1)
        status_color = red if threat_active else green
        status_text = f"ALERT: {threat_reason.upper()}" if threat_active else "MONITORING // NO ACTIVE ANOMALY"
        cv2.circle(frame, (18, h - 14), 5, status_color, -1)
        cv2.putText(frame, status_text[:60], (30, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"MODEL: {self.model_name}", (w - 310, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 165, 180), 1, cv2.LINE_AA)

        if threat_active:
            bw = min(w - 40, 440)
            bx = (w - bw) // 2
            by = 44
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 36), (25, 22, 190), -1)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 36), red, 2)
            cv2.putText(frame, f"ALERT: {threat_reason.upper()}"[:42], (bx + 14, by + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Thread 1: High-FPS capture + single-encode JPEG broadcaster
    # ------------------------------------------------------------------
    def _resize_for_stream(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        target_w = self.stream_width
        if target_w and w > target_w:
            scale = target_w / float(w)
            new_h = max(1, int(round(h * scale)))
            return cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def _capture_loop(self):
        self.cap = self._open_camera()
        t_sim = 0.0
        last_time = time.perf_counter()

        while self.is_running:
            loop_start = time.perf_counter()
            frame = None

            if self.cap is not None and self.cap.isOpened():
                ret, grabbed = self.cap.read()
                if ret and grabbed is not None:
                    frame = self._resize_for_stream(grabbed)
                    self.camera_connected = True
                else:
                    self.camera_connected = False

            if frame is None:
                t_sim += 0.04
                frame = self._resize_for_stream(self._generate_standby_frame(t_sim))

            self.frame_height, self.frame_width = frame.shape[:2]

            with self._raw_lock:
                self._latest_raw_frame = frame
                self._latest_raw_seq += 1
            self._new_raw_event.set()

            with self._state_lock:
                detections = list(self.current_detections)
                threat_active = self.threat_active
                threat_reason = self.current_threat_reason

            display_frame = frame.copy()
            self._draw_overlays(display_frame, detections, threat_active, threat_reason)

            ok, jpeg_buf = cv2.imencode(
                ".jpg",
                display_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), max(30, min(95, int(self.jpeg_quality)))],
            )
            if ok:
                jpeg_bytes = jpeg_buf.tobytes()
                self.encoded_frame_kb = round(len(jpeg_bytes) / 1024.0, 1)
                with self._frame_cond:
                    self._latest_annotated_frame = display_frame
                    self._latest_jpeg_bytes = jpeg_bytes
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

            self.frame_count += 1
            now = time.perf_counter()
            dt = now - last_time
            last_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                self.stream_fps = round(self.stream_fps * 0.85 + inst_fps * 0.15, 1) if self.stream_fps > 0 else round(inst_fps, 1)

            target_dt = 1.0 / max(5, int(self.target_stream_fps))
            elapsed = time.perf_counter() - loop_start
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

    # ------------------------------------------------------------------
    # Thread 2: Decoupled AI inference worker
    # ------------------------------------------------------------------
    def _inference_loop(self):
        last_seq = -1
        while self.is_running:
            triggered = self._new_raw_event.wait(timeout=0.5)
            if not self.is_running:
                break
            if not triggered:
                continue
            self._new_raw_event.clear()

            with self._raw_lock:
                if self._latest_raw_frame is None or self._latest_raw_seq == last_seq:
                    continue
                frame = self._latest_raw_frame.copy()
                last_seq = self._latest_raw_seq

            self._execute_and_record(frame, allow_auto_snapshot=self.camera_connected)

    def _execute_and_record(self, frame: np.ndarray, allow_auto_snapshot: bool = True, captured_by: str = "AUTO"):
        """Run detection, update telemetry state, and queue WebP snapshot if outrage detected."""
        start = time.perf_counter()
        detections, threat_active, threat_count, threat_reason, person_count = self._run_inference(frame)
        elapsed = time.perf_counter() - start
        ms = round(elapsed * 1000.0, 1)

        self.latency_ms = ms
        if elapsed > 0:
            inst_fps = 1.0 / elapsed
            self.inference_fps = (
                round(self.inference_fps * 0.8 + inst_fps * 0.2, 1)
                if self.inference_fps > 0
                else round(inst_fps, 1)
            )

        with self._state_lock:
            self.current_detections = detections
            self.threat_active = threat_active
            self.current_threat_count = threat_count
            self.current_threat_reason = threat_reason
            self.current_person_count = person_count
            self.frame_height, self.frame_width = frame.shape[:2]

        self.inference_count += 1

        if threat_active and self.auto_snapshot_enabled and allow_auto_snapshot:
            now = time.time()
            if (now - self.last_snapshot_time) >= self.snapshot_cooldown:
                self.last_snapshot_time = now
                snap_frame = frame.copy()
                self._draw_overlays(snap_frame, detections, threat_active, threat_reason)
                self.enqueue_snapshot(
                    snap_frame,
                    detections,
                    reason=threat_reason,
                    person_count=person_count,
                    captured_by=captured_by,
                )

        return {
            "detections": detections,
            "threat_active": threat_active,
            "threat_count": threat_count,
            "threat_reason": threat_reason,
            "person_count": person_count,
            "latency_ms": self.latency_ms,
            "inference_fps": self.inference_fps,
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
            "runtime": self.runtime,
            "model_name": self.model_name,
        }

    def process_external_frame(self, frame: np.ndarray, captured_by: str = "BROWSER") -> dict:
        """Process a single BGR frame uploaded from the user's browser webcam."""
        frame = self._resize_for_stream(frame)
        self.last_browser_frame_ts = time.time()
        self.encoded_frame_kb = 0.0
        result = self._execute_and_record(frame, allow_auto_snapshot=True, captured_by=captured_by)
        with self._state_lock:
            annotated = frame.copy()
            self._draw_overlays(annotated, result["detections"], result["threat_active"], result["threat_reason"])
            self._latest_annotated_frame = annotated
        return result

    # ------------------------------------------------------------------
    # Pure-NumPy YOLOv8 ONNX inference & NMS
    # ------------------------------------------------------------------
    def _run_yolo_onnx(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        sz = self.yolo_ort_size
        padded, scale, pad_left, pad_top = _letterbox(frame, sz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, 3, sz, sz)

        out = self.yolo_ort.run(None, {self.yolo_ort_input: blob})[0]
        # YOLOv8 ONNX output shape: (1, 4 + num_classes, num_boxes)
        preds = out[0].T  # (num_boxes, 4 + num_classes)
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        confidences = scores_all[np.arange(scores_all.shape[0]), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return [], 0

        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        # Convert center-xywh to top-left xywh in padded coords for NMSBoxes
        x_tl = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        y_tl = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        nms_boxes = np.stack([x_tl, y_tl, boxes_xywh[:, 2], boxes_xywh[:, 3]], axis=1).tolist()

        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), float(self.conf_threshold), float(self.iou_threshold))
        if len(indices) == 0:
            return [], 0

        detections = []
        person_count = 0
        for idx in np.array(indices).flatten():
            bx, by, bw, bh = nms_boxes[idx]
            x1 = max(0, min(w, int(round((bx - pad_left) / scale))))
            y1 = max(0, min(h, int(round((by - pad_top) / scale))))
            x2 = max(0, min(w, int(round((bx + bw - pad_left) / scale))))
            y2 = max(0, min(h, int(round((by + bh - pad_top) / scale))))
            if x2 <= x1 or y2 <= y1:
                continue
            cls_id = int(class_ids[idx])
            cls_name = self.yolo_ort_names.get(cls_id, f"Class {cls_id}")
            if cls_name.lower() == "person":
                person_count += 1
            detections.append({
                "class": cls_name,
                "confidence": round(float(confidences[idx]) * 100.0, 1),
                "box": [x1, y1, x2, y2],
                "is_outrage": self.is_outrage_class(cls_name),
            })
        return detections, person_count

    # ------------------------------------------------------------------
    # Unified inference step (ONNX Runtime preferred, PyTorch fallback)
    # ------------------------------------------------------------------
    def _run_inference(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        detections = []
        threat_reasons = []
        threat_count = 0
        is_threat = False

        # 1. Outrage 4-channel U-Net (ONNX Runtime or PyTorch)
        if self.outrage_ort is not None or self.pytorch_model is not None:
            try:
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if self.prev_gray_frame is None or self.prev_gray_frame.shape != curr_gray.shape:
                    self.prev_gray_frame = curr_gray
                    motion_diff = np.zeros_like(curr_gray)
                else:
                    motion_diff = cv2.absdiff(curr_gray, self.prev_gray_frame)
                    self.prev_gray_frame = curr_gray

                small_bgr = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
                small_diff = cv2.resize(motion_diff, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)

                tensor_np = np.empty((1, 4, 256, 256), dtype=np.float32)
                tensor_np[0, 0:3] = np.transpose(small_rgb, (2, 0, 1))
                tensor_np[0, 3] = small_diff

                if self.outrage_ort is not None:
                    heatmap = self.outrage_ort.run(None, {self.outrage_ort_input: tensor_np})[0][0, 0]
                else:
                    with torch.inference_mode():
                        heatmap = self.pytorch_model(torch.from_numpy(tensor_np))[0, 0].numpy()

                mask = (heatmap > self.conf_threshold).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                sx = w / 256.0
                sy = h / 256.0
                min_area = 1200.0 / (sx * sy)

                for cnt in contours:
                    if cv2.contourArea(cnt) > min_area:
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        max_conf = float(np.max(heatmap[y : y + bh, x : x + bw]))
                        bx = int(x * sx)
                        by = int(y * sy)
                        bx2 = min(w, int((x + bw) * sx))
                        by2 = min(h, int((y + bh) * sy))

                        threat_count += 1
                        is_threat = True
                        if "OUTRAGE / VIOLENCE" not in threat_reasons:
                            threat_reasons.append("OUTRAGE / VIOLENCE")

                        detections.append({
                            "class": "OUTRAGE / BRAWL",
                            "confidence": round(max_conf * 100.0, 1),
                            "box": [bx, by, bx2, by2],
                            "is_outrage": True,
                        })
            except Exception as e:
                print(f"[Detector] Outrage model inference error: {e}")

        # 2. YOLOv8 detection (ONNX Runtime or Ultralytics PyTorch)
        has_yolo = self.yolo_ort is not None or self.yolo_model is not None
        run_yolo = has_yolo and (
            self.model_type == "yolov8"
            or (self.enable_yolo and (self.yolo_cycle % max(1, int(self.yolo_frame_skip)) == 0))
        )
        self.yolo_cycle += 1

        if run_yolo:
            try:
                if self.yolo_ort is not None:
                    yolo_dets, p_count = self._run_yolo_onnx(frame)
                else:
                    yolo_dets = []
                    p_count = 0
                    with torch.inference_mode():
                        results = self.yolo_model.predict(
                            source=frame,
                            conf=self.conf_threshold,
                            iou=self.iou_threshold,
                            imgsz=int(self.yolo_imgsz),
                            verbose=False,
                        )
                    if results and len(results) > 0:
                        names = self.yolo_model.names or {}
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            conf = float(box.conf[0].item())
                            cls_id = int(box.cls[0].item())
                            cls_name = names.get(cls_id, f"Class {cls_id}")
                            if cls_name.lower() == "person":
                                p_count += 1
                            yolo_dets.append({
                                "class": cls_name,
                                "confidence": round(conf * 100.0, 1),
                                "box": [x1, y1, x2, y2],
                                "is_outrage": self.is_outrage_class(cls_name),
                            })
                self._last_yolo_detections = yolo_dets
                self._last_yolo_person_count = p_count
            except Exception as e:
                print(f"[Detector] YOLO prediction error: {e}")
        elif not self.enable_yolo and self.model_type != "yolov8":
            self._last_yolo_detections = []
            self._last_yolo_person_count = 0

        person_count = self._last_yolo_person_count
        for d in self._last_yolo_detections:
            detections.append(d)
            if d["is_outrage"]:
                threat_count += 1
                is_threat = True
                if d["class"] not in threat_reasons:
                    threat_reasons.append(d["class"])

        if self.crowd_alert_enabled and person_count >= self.crowd_threshold:
            is_threat = True
            threat_count += 1
            reason = f"CROWD GATHERING ({person_count} PERSONS)"
            if reason not in threat_reasons:
                threat_reasons.append(reason)

        reason_str = " & ".join(threat_reasons) if threat_reasons else "No active threats"
        return detections, is_threat, threat_count, reason_str, person_count

    # ------------------------------------------------------------------
    # Thread 3: Async WebP compression & MongoDB persistence
    # ------------------------------------------------------------------
    def _start_snapshot_worker(self):
        if self._snapshot_thread and self._snapshot_thread.is_alive():
            return
        self._snapshot_worker_running = True
        self._snapshot_thread = threading.Thread(target=self._snapshot_loop, daemon=True, name="SnapshotWorker")
        self._snapshot_thread.start()

    def _snapshot_loop(self):
        while self._snapshot_worker_running:
            try:
                job = self._snapshot_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._persist_snapshot(**job)
            except Exception as e:
                print(f"[Detector] Snapshot worker error: {e}")
            finally:
                self._snapshot_queue.task_done()

    def enqueue_snapshot(self, frame, detections, reason="Outrage Anomaly", person_count=0, captured_by="AUTO"):
        job = {
            "frame": frame,
            "detections": list(detections or []),
            "reason": reason,
            "person_count": person_count,
            "captured_by": captured_by,
        }
        try:
            self._snapshot_queue.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _persist_snapshot(self, frame, detections, reason, person_count=0, captured_by="AUTO"):
        outrage_items = [d for d in detections if d.get("is_outrage")]
        if captured_by not in ("AUTO", "BROWSER") and not outrage_items:
            threat_level = "INFO"
        elif len(outrage_items) > 1 or "OUTRAGE" in (reason or "").upper() or "WEAPON" in (reason or "").upper():
            threat_level = "CRITICAL"
        else:
            threat_level = "HIGH"

        self.session_incidents_logged += 1

        if self.db is not None:
            saved = self.db.save_outrage_event(
                frame=frame,
                detections=detections,
                reason=reason,
                threat_level=threat_level,
                camera_id=self.camera_id,
                zone=self.camera_zone,
                model_name=self.model_name,
                person_count=person_count,
                captured_by=captured_by,
                webp_quality=self.webp_quality,
            )
            if saved is not None:
                return saved

        fallback = {
            "id": f"MEM-{self.session_incidents_logged}",
            "event_id": f"MEM-{self.session_incidents_logged}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "threat_level": threat_level,
            "details": reason,
            "reason": reason,
            "detections": detections,
            "person_count": person_count,
            "camera_id": self.camera_id,
            "zone": self.camera_zone,
            "model_name": self.model_name,
            "captured_by": captured_by,
            "image_format": "webp",
            "image_size_kb": 0.0,
            "url": "",
            "storage": "offline-memory",
        }
        self._fallback_incidents.insert(0, fallback)
        if len(self._fallback_incidents) > 30:
            self._fallback_incidents.pop()
        return fallback

    def capture_manual_snapshot(self, captured_by="operator"):
        with self._state_lock:
            frame = self._latest_annotated_frame.copy() if self._latest_annotated_frame is not None else None
            detections = list(self.current_detections)
            person_count = self.current_person_count
        if frame is None:
            return None
        return self._persist_snapshot(
            frame=frame,
            detections=detections,
            reason=f"MANUAL SNAPSHOT BY {captured_by.upper()}",
            person_count=person_count,
            captured_by=captured_by,
        )

    # ------------------------------------------------------------------
    # Streaming & telemetry helpers
    # ------------------------------------------------------------------
    def wait_for_encoded_frame(self, last_seq: int = -1, timeout: float = 1.0):
        with self._frame_cond:
            if self._frame_seq == last_seq or self._latest_jpeg_bytes is None:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg_bytes

    def get_frame_jpeg(self):
        with self._frame_cond:
            return self._latest_jpeg_bytes

    def get_fallback_incidents(self):
        return list(self._fallback_incidents)

    def get_telemetry(self):
        db_status = self.db.get_status() if self.db is not None else {"connected": False}
        total_logged = db_status.get("events_count", 0) if db_status.get("connected") else len(self._fallback_incidents)
        return {
            "is_running": self.is_running,
            "camera_connected": self.camera_connected,
            "browser_cam_active": (time.time() - self.last_browser_frame_ts) < 3.0,
            "camera_index": self.camera_index,
            "camera_id": self.camera_id,
            "camera_zone": self.camera_zone,
            "stream_fps": self.stream_fps,
            "fps": self.stream_fps,
            "inference_fps": self.inference_fps,
            "latency_ms": self.latency_ms,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "encoded_frame_kb": self.encoded_frame_kb,
            "threat_active": self.threat_active,
            "threat_reason": self.current_threat_reason,
            "current_threat_count": self.current_threat_count,
            "person_count": self.current_person_count,
            "total_incidents": total_logged,
            "detections": self.current_detections,
            "runtime": self.runtime,
            "model_type": self.model_type,
            "model_name": self.model_name,
            "model_classes": self.model_classes[:30],
            "total_classes": len(self.model_classes),
            "hud_enabled": self.hud_enabled,
            "draw_boxes": self.draw_boxes,
            "crowd_alert_enabled": self.crowd_alert_enabled,
            "crowd_threshold": self.crowd_threshold,
            "auto_snapshot_enabled": self.auto_snapshot_enabled,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "custom_trigger_classes": self.custom_trigger_classes,
            "stream_width": self.stream_width,
            "jpeg_quality": self.jpeg_quality,
            "target_stream_fps": self.target_stream_fps,
            "yolo_imgsz": self.yolo_imgsz,
            "yolo_frame_skip": self.yolo_frame_skip,
            "enable_yolo": self.enable_yolo,
            "webp_quality": self.webp_quality,
            "cpu_threads": _OPTIMAL_THREADS,
            "db": db_status,
        }
