/* =========================================================
   CAMPUS SURVEILLANCE & OUTRAGE DETECTION CONTROLLER
   ========================================================= */

class TacticalAudioAlert {
  constructor() {
    this.audioCtx = null;
    this.soundEnabled = false;
    this.lastBeepTime = 0;
  }

  init() {
    if (!this.audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) this.audioCtx = new AudioCtx();
    }
    if (this.audioCtx && this.audioCtx.state === "suspended") {
      this.audioCtx.resume();
    }
  }

  playAlarm() {
    if (!this.soundEnabled) return;
    const now = Date.now();
    if (now - this.lastBeepTime < 3000) return;
    this.lastBeepTime = now;

    this.init();
    if (!this.audioCtx) return;

    try {
      const t = this.audioCtx.currentTime;
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();

      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(880, t);
      osc.frequency.exponentialRampToValueAtTime(440, t + 0.15);
      osc.frequency.exponentialRampToValueAtTime(880, t + 0.3);

      gain.gain.setValueAtTime(0.18, t);
      gain.gain.exponentialRampToValueAtTime(0.01, t + 0.45);

      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.45);
    } catch (e) {
      console.warn("Audio alert error:", e);
    }
  }
}

const audioAlert = new TacticalAudioAlert();

let availableClasses = [];
let userTriggerClasses = [];
let lastIncidentsSignature = "";
let lastDetectionsSignature = "";
let settingsHydrated = false;
let streamActive = true;
let sourceMode = "server"; // "server" | "browser"
let browserStream = null;
let browserLoopActive = false;
let browserInFlight = false;
let browserCanvas = document.createElement("canvas");
let browserCtx = browserCanvas.getContext("2d");

document.addEventListener("DOMContentLoaded", () => {
  const modeBar = document.getElementById("source-mode-bar");
  const serverCamEnabled = modeBar ? modeBar.dataset.serverCam === "true" : true;
  sourceMode = serverCamEnabled ? "server" : "browser";

  setupTabs();
  setupSourceMode();
  setupSettingsControls();
  setupOptimizationControls();
  setupClock();
  setupAudioToggle();
  setupLogout();
  setupModelUpload();
  setupStreamControls();
  setupModal();

  pollTelemetry();
  pollIncidents();
  loadModelList();

  setInterval(() => {
    if (!document.hidden) pollTelemetry();
  }, 1000);

  setInterval(() => {
    if (!document.hidden) pollIncidents();
  }, 3000);
});

// Switch between Browser Webcam (free-tier cloud) and Server MJPEG Webcam (local)
function setupSourceMode() {
  const btnBrowser = document.getElementById("btn-mode-browser");
  const btnServer = document.getElementById("btn-mode-server");
  const startBrowserBtn = document.getElementById("btn-start-browser-cam");

  if (btnBrowser) btnBrowser.addEventListener("click", () => switchSourceMode("browser"));
  if (btnServer) btnServer.addEventListener("click", () => switchSourceMode("server"));
  if (startBrowserBtn) startBrowserBtn.addEventListener("click", () => startBrowserWebcam());
}

function switchSourceMode(mode) {
  sourceMode = mode;
  const btnBrowser = document.getElementById("btn-mode-browser");
  const btnServer = document.getElementById("btn-mode-server");
  const imgEl = document.getElementById("webcam-stream");
  const browserWrap = document.getElementById("browser-cam-wrap");
  const overlay = document.getElementById("stream-paused-overlay");

  if (btnBrowser) btnBrowser.classList.toggle("active", mode === "browser");
  if (btnServer) btnServer.classList.toggle("active", mode === "server");
  if (overlay) overlay.classList.remove("active");

  if (mode === "browser") {
    if (imgEl) {
      imgEl.classList.add("hidden-el");
      imgEl.removeAttribute("src");
    }
    if (browserWrap) browserWrap.classList.remove("hidden-el");
  } else {
    stopBrowserWebcam();
    if (browserWrap) browserWrap.classList.add("hidden-el");
    if (imgEl) {
      imgEl.classList.remove("hidden-el");
      imgEl.src = "/video_feed?t=" + Date.now();
    }
    streamActive = true;
    const toggleBtn = document.getElementById("btn-toggle-stream");
    if (toggleBtn) toggleBtn.textContent = "PAUSE";
  }
}

async function startBrowserWebcam() {
  const video = document.getElementById("browser-video");
  const prompt = document.getElementById("browser-cam-prompt");
  if (!video || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Your browser does not support webcam access (requires HTTPS or localhost).");
    return;
  }
  try {
    browserStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "environment" },
      audio: false,
    });
    video.srcObject = browserStream;
    await video.play();
    if (prompt) prompt.classList.add("hidden-el");
    browserLoopActive = true;
    streamActive = true;
    const toggleBtn = document.getElementById("btn-toggle-stream");
    if (toggleBtn) toggleBtn.textContent = "PAUSE";
    runBrowserFrameLoop();
  } catch (err) {
    alert("Could not access webcam: " + (err.message || err));
  }
}

function stopBrowserWebcam() {
  browserLoopActive = false;
  if (browserStream) {
    browserStream.getTracks().forEach((t) => t.stop());
    browserStream = null;
  }
  const video = document.getElementById("browser-video");
  if (video) video.srcObject = null;
  const prompt = document.getElementById("browser-cam-prompt");
  if (prompt) prompt.classList.remove("hidden-el");
  const canvas = document.getElementById("browser-overlay");
  if (canvas) {
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

function runBrowserFrameLoop() {
  if (!browserLoopActive || sourceMode !== "browser") return;
  const video = document.getElementById("browser-video");
  if (!video || video.readyState < 2 || browserInFlight || document.hidden) {
    setTimeout(runBrowserFrameLoop, 120);
    return;
  }

  const targetW = 640;
  const scale = video.videoWidth > targetW ? targetW / video.videoWidth : 1;
  const w = Math.max(1, Math.round(video.videoWidth * scale));
  const h = Math.max(1, Math.round(video.videoHeight * scale));
  browserCanvas.width = w;
  browserCanvas.height = h;
  browserCtx.drawImage(video, 0, 0, w, h);

  browserInFlight = true;
  browserCanvas.toBlob(
    async (blob) => {
      try {
        if (!blob) return;
        const fd = new FormData();
        fd.append("frame", blob, "frame.jpg");
        const res = await fetch("/api/detect/frame", { method: "POST", body: fd });
        if (handleUnauthorized(res) || !res.ok) return;
        const data = await res.json();
        drawBrowserOverlay(data, w, h);
        renderDetections(data.detections || []);
        safeSetText("stat-ai-fps", (data.inference_fps || 0).toFixed(1));
        safeSetText("stat-latency", (data.latency_ms || 0) + " ms");
        safeSetText("stat-threats", data.threat_count || 0);
      } catch (e) {
        console.warn("Browser frame detect error:", e);
      } finally {
        browserInFlight = false;
        // Gentle pace (~5-6 FPS) stays snappy while protecting free-tier CPU limits
        if (browserLoopActive && sourceMode === "browser") {
          setTimeout(runBrowserFrameLoop, 160);
        }
      }
    },
    "image/jpeg",
    0.72
  );
}

function drawBrowserOverlay(data, srcW, srcH) {
  const canvas = document.getElementById("browser-overlay");
  const video = document.getElementById("browser-video");
  if (!canvas || !video) return;
  const rect = video.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;

  canvas.width = Math.round(rect.width);
  canvas.height = Math.round(rect.height);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const showBoxes = document.getElementById("check-boxes")?.checked !== false;
  if (!showBoxes) return;

  const sx = canvas.width / (data.frame_width || srcW);
  const sy = canvas.height / (data.frame_height || srcH);

  (data.detections || []).forEach((d) => {
    const [x1, y1, x2, y2] = d.box;
    const rx = x1 * sx;
    const ry = y1 * sy;
    const rw = (x2 - x1) * sx;
    const rh = (y2 - y1) * sy;
    const color = d.is_outrage ? "#ff2a5f" : "#00f0ff";

    ctx.strokeStyle = color;
    ctx.lineWidth = d.is_outrage ? 3 : 2;
    ctx.strokeRect(rx, ry, rw, rh);

    const label = d.is_outrage ? `OUTRAGE: ${d.class} ${d.confidence}%` : `${d.class} ${d.confidence}%`;
    ctx.font = "600 12px Inter, sans-serif";
    const tw = ctx.measureText(label).width + 10;
    const ly = Math.max(0, ry - 20);
    ctx.fillStyle = d.is_outrage ? "rgba(220, 30, 75, 0.9)" : "rgba(0, 140, 165, 0.88)";
    ctx.fillRect(rx, ly, tw, 20);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, rx + 5, ly + 14);
  });

  if (data.threat_active) {
    audioAlert.playAlarm();
  }
}

// Clock
function setupClock() {
  const clockEl = document.getElementById("hud-clock");
  const update = () => {
    if (clockEl) clockEl.textContent = new Date().toLocaleTimeString();
  };
  update();
  setInterval(update, 1000);
}

// Audio Siren Toggle
function setupAudioToggle() {
  const btn = document.getElementById("btn-audio-toggle");
  if (!btn) return;
  btn.addEventListener("click", () => {
    audioAlert.init();
    audioAlert.soundEnabled = !audioAlert.soundEnabled;
    if (audioAlert.soundEnabled) {
      btn.classList.add("btn-danger");
      btn.textContent = "SIREN: ON";
      audioAlert.playAlarm();
    } else {
      btn.classList.remove("btn-danger");
      btn.textContent = "SIREN: OFF";
    }
  });
}

// Logout
function setupLogout() {
  const btn = document.getElementById("btn-logout");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    try {
      await fetch("/api/auth/logout", { method: "POST" });
    } finally {
      window.location.href = "/login";
    }
  });
}

// Tabs
function setupTabs() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const pane = document.getElementById(btn.getAttribute("data-target"));
      if (pane) pane.classList.add("active");
    });
  });
}

// Auth redirect guard on fetch 401
function handleUnauthorized(res) {
  if (res.status === 401) {
    window.location.href = "/login";
    return true;
  }
  return false;
}

// Telemetry Polling
async function pollTelemetry() {
  try {
    const res = await fetch("/api/telemetry");
    if (handleUnauthorized(res) || !res.ok) return;
    const data = await res.json();
    renderTelemetry(data);
  } catch (err) {
    console.error("Telemetry poll failed:", err);
  }
}

function renderTelemetry(data) {
  safeSetText("stat-stream-fps", (data.stream_fps || 0).toFixed(1));
  safeSetText("stat-ai-fps", (data.inference_fps || 0).toFixed(1));
  safeSetText("stat-latency", (data.latency_ms || 0) + " ms");
  safeSetText("stat-frame-kb", (data.encoded_frame_kb || 0).toFixed(1) + " KB");
  safeSetText("stat-threats", data.current_threat_count || 0);
  safeSetText("stat-incidents", data.total_incidents || 0);
  safeSetText("stat-threads", data.cpu_threads || "-");

  safeSetText("stat-runtime", (data.runtime || "ONNX").toUpperCase());
  safeSetText("camera-id-chip", data.camera_id || "CAM-01");
  safeSetText("stream-res-chip", data.frame_width ? `${data.frame_width}x${data.frame_height}` : "-");
  safeSetText(
    "cam-status-val",
    data.browser_cam_active ? "Browser Webcam" : data.camera_connected ? "Live Webcam" : "Standby Signal"
  );
  safeSetText("cam-zone-val", data.camera_zone || "Campus Main Gate");
  safeSetText("current-model-tag", data.model_name || "Not Loaded");

  // MongoDB + WebP Storage Status
  const db = data.db || {};
  const dbBadge = document.getElementById("db-status-badge");
  if (dbBadge) {
    if (db.connected) {
      dbBadge.textContent = "CONNECTED";
      dbBadge.className = "status-badge online";
    } else {
      dbBadge.textContent = "OFFLINE";
      dbBadge.className = "status-badge offline";
    }
  }
  safeSetText("db-name-val", db.db_name || "campus_surveillance");
  safeSetText("db-images-val", `${db.images_count || 0} WebP`);
  safeSetText("db-storage-val", `${(db.storage_kb || 0).toFixed(1)} KB`);

  // Threat Assessment Card
  const threatCard = document.getElementById("threat-card");
  const threatTitle = document.getElementById("threat-status-title");
  const threatSubtitle = document.getElementById("threat-status-subtitle");

  if (data.threat_active) {
    if (threatCard) threatCard.classList.add("alert-active");
    if (threatTitle) threatTitle.textContent = "OUTRAGE DETECTED!";
    if (threatSubtitle) threatSubtitle.textContent = (data.threat_reason || "ANOMALY DETECTED").toUpperCase();
    audioAlert.playAlarm();
  } else {
    if (threatCard) threatCard.classList.remove("alert-active");
    if (threatTitle) threatTitle.textContent = "SECTOR SECURE";
    if (threatSubtitle) threatSubtitle.textContent = "Live Campus Monitoring Active";
  }

  // Hydrate control values once from backend
  if (!settingsHydrated) {
    hydrateControls(data);
    settingsHydrated = true;
  }

  renderDetections(data.detections || []);

  if (data.model_classes && data.model_classes.length > 0 && availableClasses.length === 0) {
    availableClasses = data.model_classes;
    userTriggerClasses = data.custom_trigger_classes || [];
    renderClassToggles();
  }
}

function hydrateControls(data) {
  const conf = typeof data.conf_threshold === "number" ? data.conf_threshold : 0.65;
  setVal("conf-slider", conf);
  safeSetText("conf-val", `${Math.round(conf * 100)}%`);
  const iou = typeof data.iou_threshold === "number" ? data.iou_threshold : 0.45;
  setVal("iou-slider", iou);
  safeSetText("iou-val", `${Math.round(iou * 100)}%`);

  setVal("select-stream-width", String(data.stream_width || 960));
  setVal("jpeg-q-slider", data.jpeg_quality || 72);
  safeSetText("jpeg-q-val", `${data.jpeg_quality || 72}%`);
  setVal("target-fps-slider", data.target_stream_fps || 25);
  safeSetText("target-fps-val", `${data.target_stream_fps || 25} FPS`);
  setVal("select-yolo-imgsz", String(data.yolo_imgsz || 416));
  setVal("yolo-skip-slider", data.yolo_frame_skip || 2);
  safeSetText("yolo-skip-val", `Every ${data.yolo_frame_skip || 2} frames`);
  setVal("webp-q-slider", data.webp_quality || 75);
  safeSetText("webp-q-val", `${data.webp_quality || 75}%`);
  setVal("input-camera-zone", data.camera_zone || "Campus Main Gate - Sector A");

  const yoloCheck = document.getElementById("check-yolo");
  if (yoloCheck) yoloCheck.checked = data.enable_yolo !== false;
  const autoSnap = document.getElementById("check-autosnap");
  if (autoSnap) autoSnap.checked = data.auto_snapshot_enabled !== false;
}

function renderDetections(detections) {
  const container = document.getElementById("detections-strip");
  if (!container) return;

  const sig = detections.map((d) => `${d.class}:${d.confidence}:${d.is_outrage}`).join("|");
  if (sig === lastDetectionsSignature) return;
  lastDetectionsSignature = sig;

  if (detections.length === 0) {
    container.innerHTML = `<span class="muted-mono">No objects currently in view</span>`;
    return;
  }

  container.innerHTML = detections
    .map(
      (d) => `
      <div class="detection-pill ${d.is_outrage ? "threat-pill" : ""}">
        ${escapeHtml(d.class)} <span>${d.confidence}%</span>
      </div>`
    )
    .join("");
}

// Incidents Polling (MongoDB + WebP)
async function pollIncidents() {
  try {
    const levelFilter = document.getElementById("filter-threat-level");
    const level = levelFilter ? levelFilter.value : "";
    const qs = level ? `?threat_level=${encodeURIComponent(level)}&limit=50` : "?limit=50";

    const res = await fetch("/api/incidents" + qs);
    if (handleUnauthorized(res) || !res.ok) return;
    const data = await res.json();
    renderIncidentList(data.incidents || []);
  } catch (err) {
    console.error("Incidents poll failed:", err);
  }
}

function renderIncidentList(incidents) {
  const listEl = document.getElementById("incidents-list");
  if (!listEl) return;

  const sig = incidents.map((i) => `${i.event_id}:${i.image_id}`).join("|");
  if (sig === lastIncidentsSignature) return;
  lastIncidentsSignature = sig;

  if (incidents.length === 0) {
    listEl.innerHTML = `<div class="empty-state">No outrage events recorded yet.</div>`;
    return;
  }

  listEl.innerHTML = incidents
    .map((item) => {
      const levelClass = item.threat_level === "INFO" ? "info" : item.threat_level === "HIGH" ? "high" : "";
      const thumbHtml = item.url
        ? `<img src="${item.url}" class="incident-thumb" loading="lazy" alt="WebP Snapshot"
             data-url="${item.url}"
             data-meta="${escapeAttr(`${item.event_id} · ${item.threat_level} · ${item.details} · ${item.timestamp} · WEBP ${item.image_size_kb} KB`)}"
             onclick="openModalFromEl(this)" />`
        : `<div class="incident-thumb-placeholder">NO IMG</div>`;

      return `
        <div class="incident-item">
          ${thumbHtml}
          <div class="incident-info">
            <div class="incident-top-line">
              <span class="incident-badge ${levelClass}">${escapeHtml(item.threat_level)} ALERT</span>
              <span class="webp-tag">WEBP ${item.image_size_kb || 0} KB</span>
            </div>
            <span class="incident-details" title="${escapeAttr(item.details)}">${escapeHtml(item.details)}</span>
            <span class="incident-time">${escapeHtml(item.timestamp)} &middot; ${escapeHtml(item.camera_id || "CAM-01")}</span>
          </div>
          <button type="button" class="incident-del-btn" title="Delete event" onclick="deleteIncident('${escapeAttr(item.event_id)}')">&times;</button>
        </div>`;
    })
    .join("");
}

window.deleteIncident = async function (eventId) {
  try {
    const res = await fetch(`/api/incidents/${encodeURIComponent(eventId)}`, { method: "DELETE" });
    if (handleUnauthorized(res)) return;
    if (res.ok) {
      lastIncidentsSignature = "";
      pollIncidents();
      pollTelemetry();
    }
  } catch (e) {
    console.error("Delete incident failed:", e);
  }
};

// Stream Controls & Manual WebP Snapshot
function setupStreamControls() {
  const btnSnapshot = document.getElementById("btn-manual-snapshot");
  if (btnSnapshot) {
    btnSnapshot.addEventListener("click", async () => {
      btnSnapshot.disabled = true;
      btnSnapshot.textContent = "SAVING WEBP...";
      try {
        const res = await fetch("/api/snapshot/manual", { method: "POST" });
        if (handleUnauthorized(res)) return;
        const data = await res.json();
        if (data.status === "success") {
          lastIncidentsSignature = "";
          pollIncidents();
          pollTelemetry();
        }
      } catch (e) {
        console.error("Manual snapshot failed:", e);
      } finally {
        setTimeout(() => {
          btnSnapshot.disabled = false;
          btnSnapshot.textContent = "SNAPSHOT";
        }, 600);
      }
    });
  }

  const btnToggle = document.getElementById("btn-toggle-stream");
  const imgEl = document.getElementById("webcam-stream");
  const overlay = document.getElementById("stream-paused-overlay");

  if (btnToggle && imgEl) {
    btnToggle.addEventListener("click", async () => {
      if (sourceMode === "browser") {
        if (browserLoopActive) {
          stopBrowserWebcam();
          streamActive = false;
          btnToggle.textContent = "RESUME";
        } else {
          await startBrowserWebcam();
        }
        return;
      }

      const action = streamActive ? "stop" : "start";
      try {
        const res = await fetch("/api/stream/control", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action }),
        });
        if (handleUnauthorized(res)) return;

        streamActive = !streamActive;
        if (streamActive) {
          imgEl.src = "/video_feed?t=" + Date.now();
          if (overlay) overlay.classList.remove("active");
          btnToggle.textContent = "PAUSE";
        } else {
          imgEl.removeAttribute("src");
          if (overlay) overlay.classList.add("active");
          btnToggle.textContent = "RESUME";
        }
      } catch (e) {
        console.error("Stream toggle failed:", e);
      }
    });
  }

  const btnClear = document.getElementById("btn-clear-incidents");
  if (btnClear) {
    btnClear.addEventListener("click", async () => {
      if (!confirm("Delete all outrage events and WebP images from MongoDB?")) return;
      const res = await fetch("/api/incidents/clear", { method: "POST" });
      if (handleUnauthorized(res)) return;
      lastIncidentsSignature = "";
      pollIncidents();
      pollTelemetry();
    });
  }

  const filterSelect = document.getElementById("filter-threat-level");
  if (filterSelect) {
    filterSelect.addEventListener("change", () => {
      lastIncidentsSignature = "";
      pollIncidents();
    });
  }
}

// Settings Controls
function setupSettingsControls() {
  bindSlider("conf-slider", "conf-val", (v) => `${Math.round(v * 100)}%`, (v) => ({ conf_threshold: parseFloat(v) }));
  bindSlider("iou-slider", "iou-val", (v) => `${Math.round(v * 100)}%`, (v) => ({ iou_threshold: parseFloat(v) }));

  bindCheckbox("check-hud", "hud_enabled");
  bindCheckbox("check-boxes", "draw_boxes");
  bindCheckbox("check-yolo", "enable_yolo");
  bindCheckbox("check-crowd", "crowd_alert_enabled");
  bindCheckbox("check-autosnap", "auto_snapshot_enabled");

  const camSelect = document.getElementById("select-camera");
  if (camSelect) {
    camSelect.addEventListener("change", (e) => {
      updateSetting({ camera_index: parseInt(e.target.value, 10) });
    });
  }

  const saveZoneBtn = document.getElementById("btn-save-zone");
  const zoneInput = document.getElementById("input-camera-zone");
  if (saveZoneBtn && zoneInput) {
    saveZoneBtn.addEventListener("click", async () => {
      const zone = zoneInput.value.trim();
      if (!zone) return;
      await updateSetting({ camera_zone: zone });
      pollTelemetry();
    });
  }
}

// Stream Optimization Controls
function setupOptimizationControls() {
  const widthSel = document.getElementById("select-stream-width");
  if (widthSel) {
    widthSel.addEventListener("change", (e) => updateSetting({ stream_width: parseInt(e.target.value, 10) }));
  }

  const imgszSel = document.getElementById("select-yolo-imgsz");
  if (imgszSel) {
    imgszSel.addEventListener("change", (e) => updateSetting({ yolo_imgsz: parseInt(e.target.value, 10) }));
  }

  bindSlider("jpeg-q-slider", "jpeg-q-val", (v) => `${v}%`, (v) => ({ jpeg_quality: parseInt(v, 10) }));
  bindSlider("target-fps-slider", "target-fps-val", (v) => `${v} FPS`, (v) => ({ target_stream_fps: parseInt(v, 10) }));
  bindSlider("yolo-skip-slider", "yolo-skip-val", (v) => `Every ${v} frames`, (v) => ({ yolo_frame_skip: parseInt(v, 10) }));
  bindSlider("webp-q-slider", "webp-q-val", (v) => `${v}%`, (v) => ({ webp_quality: parseInt(v, 10) }));
}

function bindSlider(sliderId, labelId, formatFn, payloadFn) {
  const slider = document.getElementById(sliderId);
  const label = document.getElementById(labelId);
  if (!slider || !label) return;
  slider.addEventListener("input", (e) => {
    label.textContent = formatFn(e.target.value);
  });
  slider.addEventListener("change", (e) => {
    updateSetting(payloadFn(e.target.value));
  });
}

function bindCheckbox(id, key) {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener("change", (e) => {
    updateSetting({ [key]: e.target.checked });
  });
}

async function updateSetting(payload) {
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    handleUnauthorized(res);
  } catch (err) {
    console.error("Failed to update setting:", err);
  }
}

// Class Trigger Toggles
function renderClassToggles() {
  const container = document.getElementById("classes-toggle-list");
  if (!container) return;

  container.innerHTML = availableClasses
    .map((cls) => {
      const checked = userTriggerClasses.includes(cls.toLowerCase()) ? "checked" : "";
      return `
        <label class="class-chip-label">
          <input type="checkbox" class="cls-checkbox" value="${escapeAttr(cls)}" ${checked} onchange="onClassToggleChange()">
          ${escapeHtml(cls)}
        </label>`;
    })
    .join("");
}

window.onClassToggleChange = async function () {
  const checked = Array.from(document.querySelectorAll(".cls-checkbox:checked")).map((cb) => cb.value.toLowerCase());
  userTriggerClasses = checked;
  await updateSetting({ custom_trigger_classes: checked });
};

// Model List & Upload
async function loadModelList() {
  const select = document.getElementById("select-model");
  if (!select) return;

  try {
    const res = await fetch("/api/model/list");
    if (handleUnauthorized(res) || !res.ok) return;
    const data = await res.json();

    select.innerHTML = "";
    (data.available_models || []).forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = `${m.name} — ${m.location}`;
      if (m.path === data.current_path) opt.selected = true;
      select.appendChild(opt);
    });

    select.onchange = async (e) => {
      const path = e.target.value;
      if (!path) return;
      const loadRes = await fetch("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      if (handleUnauthorized(loadRes)) return;
      const loadData = await loadRes.json();
      if (loadData.status === "success") {
        availableClasses = loadData.classes || [];
        renderClassToggles();
        pollTelemetry();
      }
    };
  } catch (e) {
    console.error("Failed to fetch model list:", e);
  }
}

function setupModelUpload() {
  const dropzone = document.getElementById("model-dropzone");
  const fileInput = document.getElementById("model-file-input");
  const uploadStatus = document.getElementById("model-upload-status");
  if (!dropzone || !fileInput) return;

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--accent-cyan)";
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.style.borderColor = "var(--border-color)";
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "var(--border-color)";
    if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) handleFileUpload(fileInput.files[0]);
  });

  async function handleFileUpload(file) {
    if (!file.name.toLowerCase().endsWith(".onnx") && !file.name.toLowerCase().endsWith(".pt")) {
      alert("Please upload an .onnx or .pt model file");
      return;
    }
    const formData = new FormData();
    formData.append("model_file", file);
    if (uploadStatus) uploadStatus.textContent = `Uploading ${file.name}...`;

    try {
      const res = await fetch("/api/model/upload", { method: "POST", body: formData });
      if (handleUnauthorized(res)) return;
      const data = await res.json();
      if (data.status === "success") {
        if (uploadStatus) uploadStatus.textContent = `Active: ${data.model_name}`;
        loadModelList();
        availableClasses = data.classes || [];
        renderClassToggles();
        pollTelemetry();
      } else {
        if (uploadStatus) uploadStatus.textContent = `Error: ${data.message || "Upload failed"}`;
      }
    } catch (err) {
      if (uploadStatus) uploadStatus.textContent = "Upload failed";
      console.error(err);
    }
  }
}

// Modal Preview
function setupModal() {
  const modal = document.getElementById("snapshot-modal");
  const closeBtn = document.getElementById("modal-close");
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("active");
    });
  }
  if (closeBtn && modal) {
    closeBtn.addEventListener("click", () => modal.classList.remove("active"));
  }
}

window.openModalFromEl = function (el) {
  const modal = document.getElementById("snapshot-modal");
  const modalImg = document.getElementById("modal-img");
  const modalMeta = document.getElementById("modal-meta");
  if (modal && modalImg) {
    modalImg.src = el.dataset.url || "";
    if (modalMeta) modalMeta.textContent = el.dataset.meta || "";
    modal.classList.add("active");
  }
};

// Utilities
function safeSetText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function setVal(id, val) {
  const el = document.getElementById(id);
  if (el) el.value = val;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function escapeAttr(str) {
  return escapeHtml(str);
}
