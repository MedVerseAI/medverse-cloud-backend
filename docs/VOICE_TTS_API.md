# MedVerse AI — Real-Time Streaming Voice & TTS API Contract

This document defines the shared WebSocket and internal HTTP streaming contracts between `medverse-cloud-backend` (standalone TTS microservice or monolith) and all clients (`medverse-vr-client` on Meta Quest 3, upstream STT/RAG orchestrators, and `tools/tts_test_client.html`).

---

## 1. Endpoints

| Method / Scheme | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness & configuration check returning active `tts_provider`, `ready` / `provider_ready`, wire audio format, and loaded `manifest.json` entity count |
| `GET` | `/readyz` | Readiness probe returning `200 OK` only after lifespan warmup completes and the active provider is loaded (`503 Service Unavailable` while warming up or unloaded) |
| `GET` | `/` | Interactive browser streaming PCM16 test player (`tools/tts_test_client.html`) |
| `POST` | `/internal/tts/stream` | Internal HTTP microservice streaming endpoint returning raw `audio/pcm` (`24000 Hz`, mono, `pcm_s16le`) chunks as sentences finish synthesizing |
| `WS` | `/api/v1/tutor/voice` | Full-duplex voice session WebSocket (JSON control frames + raw binary PCM16 downlink frames + instant barge-in) |

---

## 2. Shared Audio Wire Format (Server → Client)

- **Encoding:** `pcm_s16le` (16-bit signed little-endian linear PCM, zero container header overhead)
- **Sample Rate:** `24000 Hz`
- **Channels:** `1` (mono)
- **Chunk Sizing:** `20–40 ms` (`960–1920` bytes, default `30 ms` = `1440` bytes), strictly even byte count (`len(frame) % 2 == 0`)

Why raw `pcm_s16le`?
1. Zero container/codec latency — first 30 ms frame plays immediately in Web Audio API and Unity `OnAudioFilterRead`.
2. **100% pure C# on Meta Quest 3 (Android ARM64)** — no native `.so` plugins or MP3/Opus decoders required.

---

## 3. Internal HTTP Streaming Endpoint (`POST /internal/tts/stream`)

Designed for service-to-service calls over a shared Docker network (e.g. `http://tts:8000/internal/tts/stream`) from the backend team's STT/RAG orchestrator. Reuses the exact same markdown sanitizer (`strip_markdown`), medical `PronunciationLexicon`, `StreamingSentenceChunker`, and `BaseTTSProvider` pipeline as WebSocket streaming.

### Request Body (`application/json`)

```json
{
  "text": "The **hippocampus** (`rHipp_L`) consolidates declarative memory.",
  "voice": null,
  "speed": null
}
```

- `text` *(required, `1..8000` chars)*: Non-empty text containing speakable content; blank or markdown-only inputs return **HTTP `422`**.
- `voice` *(optional, `str | null`)*: Per-request voice/model override (defaults to `KOKORO_VOICE=af_heart`, `DEEPGRAM_MODEL`, or `ELEVENLABS_VOICE_ID`).
- `speed` *(optional, `float | null`, `0.5..2.0`)*: Per-request speech rate override (defaults to `1.0`).

### Response (`200 OK`, `Content-Type: audio/pcm`)

Response headers:
- `X-Audio-Sample-Rate: 24000`
- `X-Audio-Channels: 1`
- `X-Audio-Encoding: pcm_s16le`
- `X-TTS-Provider: kokoro | deepgram | elevenlabs | mock`

The response body streams raw `pcm_s16le` byte chunks progressively as each clause/sentence finishes synthesizing. If the upstream caller closes the HTTP connection mid-stream, `request.is_disconnected()` triggers immediate synthesis cancellation.

### Quick `curl` Smoke Test

```bash
curl -fSN -X POST http://localhost:8000/internal/tts/stream \
  -H "Content-Type: application/json" \
  -d '{"text":"The **precentral gyrus** (`A4hf_L`) controls voluntary movement across `C1-C7`."}' \
  --output /tmp/test_24k_mono.pcm
```

---

## 4. WebSocket Control Messages (`WS /api/v1/tutor/voice`)

### Client → Server (JSON UTF-8 Text Frames)

1. **Speak arbitrary text** (with optional selected anatomical structure):
```json
{
  "type": "speak_text",
  "text": "The hippocampus sits deep in the medial temporal lobe.",
  "selected_entity_id": "brainnetome:215"
}
```

2. **Speak simulated token-by-token Anatomy RAG response**:
```json
{
  "type": "speak_mock_rag",
  "topic": "hippocampus"
}
```
Supported `topic` values: `"hippocampus"`, `"precentral_gyrus"`, `"cerebellum"`, `"spine"`.

3. **Instant Barge-In / Interrupt**:
```json
{
  "type": "tts_cancel",
  "utterance_id": "u1"
}
```
*(If `utterance_id` is omitted or `null`, the currently active utterance is cancelled.)*

### Server → Client

1. **Utterance Start** (always sent immediately before the first binary PCM frame):
```json
{
  "type": "tts_start",
  "utterance_id": "u1",
  "sample_rate": 24000,
  "channels": 1,
  "encoding": "pcm_s16le",
  "highlight_entity_ids": ["brainnetome:215", "brainnetome:216", "brainnetome:217", "brainnetome:218"],
  "text": "The hippocampus is a seahorse-shaped structure..."
}
```

2. **Audio Stream:** `N` raw binary WebSocket frames containing `pcm_s16le` audio.

3. **Utterance Completed Normally:**
```json
{
  "type": "tts_end",
  "utterance_id": "u1",
  "ttfa_ms": 420,
  "total_audio_ms": 5420,
  "chunks_sent": 181
}
```

4. **Utterance Interrupted / Cancelled:**
```json
{
  "type": "tts_cancelled",
  "utterance_id": "u1"
}
```

5. **Validation / Synthesis Error:**
```json
{
  "type": "tts_error",
  "utterance_id": "u1",
  "message": "Invalid control message: ..."
}
```

---

## 5. Provider Switching (`TTS_PROVIDER`)

Switch providers via environment variables with zero client changes:

| `TTS_PROVIDER` | Backend | Requires API Key? | Native PCM Output |
|---|---|---|---|
| `kokoro` *(offline default)* | Local Kokoro-82M v1.0 INT8 ONNX (`kokoro-v1.0.int8.onnx`, `af_heart`, CPU) | No | 24 kHz float32 → `pcm_s16le` |
| `deepgram` | Deepgram Aura-2 REST Streaming | `DEEPGRAM_API_KEY` | `encoding=linear16&sample_rate=24000&container=none` |
| `elevenlabs` | ElevenLabs Flash v2.5 Streaming | `ELEVENLABS_API_KEY` | `output_format=pcm_24000` |
| `mock` | Deterministic offline tone generator | No | Synthetic 24 kHz `pcm_s16le` |

---

## 6. Docker & GHCR Microservice Handoff

Pre-built multi-architecture (`linux/amd64`, `linux/arm64` — works natively on Linux servers & Apple Silicon Macs) images are published via `.github/workflows/tts-docker.yml` to **GitHub Container Registry**:

- **Offline neural image (Kokoro-82M INT8 `kokoro-v1.0.int8.onnx` baked into `/app/models/`):**
  `ghcr.io/medverseai/medverse-tts:kokoro` *(also tagged `:latest` on `main` / `tts-v*` releases)*
- **Lightweight cloud image (no ONNX weights baked in):**
  `ghcr.io/medverseai/medverse-tts:cloud`

### Run with Docker Compose

```bash
# Offline Kokoro-82M INT8 (zero API keys required)
docker compose -f docker-compose.tts.yml up

# Lightweight Cloud target (Deepgram Aura-2)
DEEPGRAM_API_KEY=your_key docker compose -f docker-compose.tts.yml --profile cloud up tts-cloud
```

### Build Locally from Source

```bash
# Build & run offline Kokoro INT8 target (default, ~88 MB weights)
docker build --target kokoro -t medverse-tts:kokoro .
docker run --rm -p 8000:8000 medverse-tts:kokoro

# Optional: build with FP32 weights instead
docker build --target kokoro --build-arg KOKORO_MODEL_FILE=kokoro-v1.0.onnx -t medverse-tts:kokoro-fp32 .

# Build & run lightweight Cloud target (smoke test with mock or pass DEEPGRAM_API_KEY)
docker build --target cloud -t medverse-tts:cloud .
docker run --rm -p 8000:8000 -e TTS_PROVIDER=mock medverse-tts:cloud
```

---

## 7. Zero-Conflict Teammate Integration Seams

`app/voice/session.py` (`VoiceSession`) isolates TTS so parallel tracks plug in cleanly:

- **STT / VAD Track (`app/voice/stt.py`, owned by Malak):**
  - Call `await session.on_user_started_speaking()` when VAD detects user voice → immediately aborts TTS (`tts_cancelled`).
  - Call `await session.on_stt_transcript_final(transcript, selected_entity_id=..., rag_responder=...)` when STT produces a final transcript.
- **Anatomy RAG Track (Issue #2, `/api/v1/tutor/ask`):**
  - Call `await session.speak_rag_stream(token_stream_factory, highlight_entity_ids, preview_text)` in-process, **or** call `POST http://tts:8000/internal/tts/stream` over the shared Docker network.
