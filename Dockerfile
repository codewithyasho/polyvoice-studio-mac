# Stage 1: Build React + Vite frontend
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY studio/frontend/package.json studio/frontend/package-lock.json ./
RUN npm ci
COPY studio/frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 runtime with FFmpeg, Chatterbox, and PolyVoice Studio
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    espeak-ng \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY studio/backend/requirements-docker.txt /app/studio/backend/requirements-docker.txt
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /app/studio/backend/requirements-docker.txt && \
    git clone --depth 1 https://github.com/resemble-ai/chatterbox.git /app/repos/chatterbox && \
    pip install --no-deps -e /app/repos/chatterbox

COPY studio/backend /app/studio/backend
COPY --from=frontend-builder /build/frontend/dist /app/studio/frontend/dist

RUN mkdir -p /app/studio/data/outputs /app/studio/data/voices /app/studio/data/uploads

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/api/health || exit 1

CMD ["uvicorn", "studio.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
