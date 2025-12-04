FROM python:3.11-slim

# Avoid .pyc and ensure logs are flushed
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install minimal system deps needed by OpenCV (cv2)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN useradd -m appuser

WORKDIR /app

# Install Python deps
COPY requirements.txt .

# 1) Upgrade pip
# 2) Install CPU-only torch + torchvision
# 3) Install the rest (fastapi, ultralytics, etc.)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
         torch torchvision \
         --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code + model
COPY . .

RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
