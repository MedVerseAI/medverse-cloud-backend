# syntax=docker/dockerfile:1.7

# =============================================================================
# Stage 1: Common Runtime Base (Python 3.11 + curl + audio/phonemizer libs)
# =============================================================================
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/medverse

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libsndfile1 \
        espeak-ng \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system medverse \
    && useradd --system --gid medverse --create-home --home-dir /home/medverse medverse

WORKDIR /app

# =============================================================================
# Stage 2: Lightweight Cloud Target (Deepgram Aura-2 / ElevenLabs / Mock)
# No ONNX weights baked in — zero secrets embedded.
# =============================================================================
FROM base AS cloud

LABEL org.opencontainers.image.source="https://github.com/MedVerseAI/medverse-cloud-backend" \
      org.opencontainers.image.description="MedVerse AI Real-Time Streaming TTS Microservice" \
      org.opencontainers.image.licenses="MIT"

COPY pyproject.toml README.md ./
COPY app ./app
COPY tools ./tools

RUN pip install --no-cache-dir . \
    && chown -R medverse:medverse /app /home/medverse

ENV TTS_PROVIDER=deepgram \
    TTS_CHUNK_MS=30 \
    WARMUP_ON_STARTUP=true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

USER medverse

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# Stage 3: Download Kokoro-82M v1.0 ONNX Weights (cached independently of app/)
# Defaults to quantized INT8 (~88 MB); pass --build-arg KOKORO_MODEL_FILE=kokoro-v1.0.onnx for FP32.
# =============================================================================
FROM base AS kokoro-models

ARG KOKORO_RELEASE_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
ARG KOKORO_MODEL_FILE="kokoro-v1.0.int8.onnx"

RUN mkdir -p /models \
    && curl -fsSL -o "/models/${KOKORO_MODEL_FILE}" "${KOKORO_RELEASE_URL}/${KOKORO_MODEL_FILE}" \
    && curl -fsSL -o /models/voices-v1.0.bin "${KOKORO_RELEASE_URL}/voices-v1.0.bin" \
    && ls -lh /models/

# =============================================================================
# Stage 4: Self-Contained Offline Neural Target (Kokoro-82M INT8 ONNX baked in)
# =============================================================================
FROM cloud AS kokoro

ARG KOKORO_MODEL_FILE="kokoro-v1.0.int8.onnx"

USER root

RUN pip install --no-cache-dir ".[local-tts]"

COPY --from=kokoro-models --chown=medverse:medverse /models/ /app/models/

ENV TTS_PROVIDER=kokoro \
    TTS_MODEL_DIR=/app/models \
    KOKORO_MODEL_FILE=${KOKORO_MODEL_FILE} \
    KOKORO_MODEL_PATH=/app/models/${KOKORO_MODEL_FILE} \
    KOKORO_VOICES_PATH=/app/models/voices-v1.0.bin \
    KOKORO_VOICE=af_heart \
    KOKORO_SPEED=1.0 \
    KOKORO_LANG=en-us

USER medverse
