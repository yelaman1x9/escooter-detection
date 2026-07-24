# Model weights and the CLIP text encoder are baked in at build time, so a
# started container needs no network and serves its first detection immediately.
FROM python:3.11-slim

# opencv (via ultralytics) needs these; the rest of the image stays slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Everything lives under /app, including caches, so one chown covers it.
ENV HOME=/app \
    YOLO_CONFIG_DIR=/app/.config/Ultralytics \
    MPLCONFIGDIR=/app/.cache/matplotlib \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    YOLO_AUTOINSTALL=false

WORKDIR /app

# CPU-only torch first, from PyTorch's own index. Installing ultralytics before
# this would drag in the CUDA build and add several GB to the image.
RUN pip install --no-cache-dir \
        torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Mirrors the dependencies in pyproject.toml.
RUN pip install --no-cache-dir \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        "python-multipart>=0.0.9" \
        "pillow>=10.1" \
        "ultralytics>=8.3"

# YOLO-World embeds its text prompts with CLIP. Ultralytics would normally pip
# install this fork on first use, but that needs git at runtime and we want the
# image self-contained (YOLO_AUTOINSTALL=false above). git is fetched, used, and
# dropped in one layer so it leaves nothing behind.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && pip install --no-cache-dir "clip @ git+https://github.com/ultralytics/CLIP.git" \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

COPY main.py ./
COPY app ./app

# Warm the caches: downloads yolov8s-worldv2.pt into /app and the CLIP text
# encoder into /app/.cache, then exercises one real inference.
RUN python -c "\
from PIL import Image; \
from app.detector import Detector; \
d = Detector(); \
d.detect(Image.new('RGB', (640, 480)), ['electric scooter'], 0.1); \
print('warmup complete')"

RUN useradd --create-home --home-dir /app --shell /usr/sbin/nologin app \
    && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health').read()"

CMD ["python", "main.py"]
