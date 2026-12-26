FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SERVER_CAMERA_ENABLED=false \
    SESSION_COOKIE_SECURE=true \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    WEBP_QUALITY=75 \
    WEBP_MAX_WIDTH=640

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install slim CPU-only dependencies (NO PyTorch / Ultralytics — runs inside 512 MB RAM free tier)
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy app code + lightweight ONNX models only
COPY app.py db.py detector.py ./
COPY templates ./templates
COPY static/css ./static/css
COPY static/js ./static/js
COPY models/best.onnx models/yolov8n.onnx models/yolov8n_classes.json ./models/

EXPOSE 5000

# Single worker (-w 1) with 4 threads keeps RAM low and shares one ONNX session safely
CMD ["sh", "-c", "gunicorn -w 1 --threads 4 --timeout 120 --keep-alive 5 -b 0.0.0.0:${PORT:-5000} app:app"]
