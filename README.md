# medverse-cloud-backend

Python FastAPI server, Real-Time Streaming TTS microservice (WebSocket + internal HTTP PCM streaming), Voice Session orchestration seam, and upcoming Anatomy RAG & STT APIs.

## Quickstart — Docker Microservice (Recommended for Backend Team)

Multi-arch (`linux/amd64` + `linux/arm64`) images are built by [`.github/workflows/tts-docker.yml`](.github/workflows/tts-docker.yml) and published to GitHub Container Registry (`ghcr.io/medverseai/medverse-tts`).

### Option A: Self-Contained Offline Kokoro-82M INT8 Neural TTS (Zero API Keys)

Uses quantized `kokoro-v1.0.int8.onnx` (~88 MB) by default for fast CPU inference (`af_heart` voice, sentence-length warmup before `/readyz` returns `200`).

```bash
# Pull & run via Docker Compose (or add --build to build locally from source)
docker compose -f docker-compose.tts.yml up
```

Or run the container directly:

```bash
docker build --target kokoro -t medverse-tts:kokoro .
docker run --rm -p 8000:8000 medverse-tts:kokoro

# Optional: build with FP32 weights instead
# docker build --target kokoro --build-arg KOKORO_MODEL_FILE=kokoro-v1.0.onnx -t medverse-tts:kokoro-fp32 .
```

### Option B: Lightweight Cloud TTS (Deepgram Aura-2 / ElevenLabs Flash)

```bash
DEEPGRAM_API_KEY=your_key \
  docker compose -f docker-compose.tts.yml --profile cloud up tts-cloud
```

Or build/run locally:

```bash
docker build --target cloud -t medverse-tts:cloud .
docker run --rm -p 8000:8000 -e TTS_PROVIDER=deepgram -e DEEPGRAM_API_KEY=your_key medverse-tts:cloud
```

### Verify Running Container

- **Liveness:** `GET http://localhost:8000/health`
- **Readiness (200 only once Kokoro/provider is warmed & loaded):** `GET http://localhost:8000/readyz`
- **Browser Test Player:** `http://localhost:8000/`
- **VR / Browser WebSocket:** `ws://localhost:8000/api/v1/tutor/voice`
- **Internal Service-to-Service HTTP PCM Stream:**
  ```bash
  curl -fSN -X POST http://localhost:8000/internal/tts/stream \
    -H "Content-Type: application/json" \
    -d '{"text":"The **hippocampus** (`rHipp_L`) consolidates declarative memory."}' \
    --output /tmp/hippocampus_24k_mono.pcm
  ```

---

## Quickstart — Local Python (Without Docker)

```bash
TTS_PROVIDER=kokoro uvicorn app.main:app --host 0.0.0.0 --port 8000
```

See [`.env.example`](.env.example) for all environment variables and [`docs/VOICE_TTS_API.md`](docs/VOICE_TTS_API.md) for the complete WebSocket + HTTP wire contract.

## Architecture (Zero-Conflict Layout)

```text
app/
├── main.py                      # FastAPI app (/health, /readyz, /, lifespan warmup)
├── config.py                    # Typed pydantic-settings configuration
├── api/
│   ├── tts_http.py              # POST /internal/tts/stream (raw 24 kHz audio/pcm)
│   └── voice_ws.py              # WS /api/v1/tutor/voice endpoint
└── voice/
    ├── protocol.py              # Shared 24 kHz mono pcm_s16le wire & HTTP schemas
    ├── pronunciation_lexicon.json # Editable neuroanatomy / spine / FMA / BN lexicon
    ├── text_chunker.py          # Markdown stripper + lexicon + streaming sentence chunker
    ├── tts_base.py              # BaseTTSProvider ABC + PcmFrameAligner + WAV helper
    ├── tts_providers.py         # Kokoro ONNX, Deepgram Aura-2, ElevenLabs Flash, Mock
    ├── mock_rag.py              # Token-by-token simulated RAG using real manifest.json IDs
    ├── tts_service.py           # Chunking + TTS provider orchestrator + TTFA telemetry
    └── session.py               # VoiceSession barge-in & STT/RAG integration seam
tools/
└── tts_test_client.html         # Self-contained Web Audio API streaming PCM16 player
Dockerfile                       # Multi-target (cloud + offline kokoro) non-root image
docker-compose.tts.yml           # Copy-pasteable backend team deployment stack
.github/workflows/tts-docker.yml # Multi-arch (amd64/arm64) GHCR publisher workflow
tests/                           # Automated pytest suite (unit, WS, HTTP, mocked cloud, Kokoro)
```

## Running Tests & Linting

```bash
pytest -v
ruff check app tests
```
