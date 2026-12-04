# MedVerse AI — Real-Time Streaming Voice & TTS API Contract

This document defines the shared WebSocket wire protocol between `medverse-cloud-backend` and all real-time clients (`medverse-vr-client` on Meta Quest 3 and `tools/tts_test_client.html`).

---

## 1. Endpoints

| Method / Scheme | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness check returning active `tts_provider`, wire audio format, and loaded `manifest.json` entity count |
| `GET` | `/` | Interactive browser streaming PCM16 test player (`tools/tts_test_client.html`) |
| `WS` | `/api/v1/tutor/voice` | Full-duplex voice session WebSocket (JSON control frames + raw binary PCM16 downlink frames) |

---

## 2. Shared Audio Wire Format (Server → Client)

- **Frame Type:** WebSocket **Binary** frame
- **Encoding:** `pcm_s16le` (16-bit signed little-endian linear PCM, zero header overhead)
- **Sample Rate:** `24000 Hz`
- **Channels:** `1` (mono)
- **Chunk Sizing:** `20–40 ms` (`960–1920` bytes, default `30 ms` = `1440` bytes), strictly even byte count (`len(frame) % 2 == 0`)

Why raw `pcm_s16le` over WebSocket?
1. Zero container/codec latency (first 30 ms frame plays immediately in Web Audio API and Unity `OnAudioFilterRead`).
2. **100% pure C# on Meta Quest 3 (Android ARM64)** — no native `.so` plugins or MP3/Opus decoders required.

---

## 3. Control Messages (JSON UTF-8 Text Frames)

### Client → Server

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

## 4. Provider Switching (`TTS_PROVIDER`)

Switch providers via environment variables with zero client changes:

| `TTS_PROVIDER` | Backend | Requires API Key? | Native PCM Output |
|---|---|---|---|
| `kokoro` *(default)* | Local Kokoro v1.0 ONNX (offline CPU) | No | 24 kHz float32 → `pcm_s16le` |
| `deepgram` | Deepgram Aura-2 REST Streaming | `DEEPGRAM_API_KEY` | `encoding=linear16&sample_rate=24000&container=none` |
| `elevenlabs` | ElevenLabs Flash v2.5 Streaming | `ELEVENLABS_API_KEY` | `output_format=pcm_24000` |
| `mock` | Deterministic offline tone generator | No | Synthetic 24 kHz `pcm_s16le` |

---

## 5. Zero-Conflict Teammate Integration Seams

`app/voice/session.py` (`VoiceSession`) isolates TTS so parallel tracks plug in cleanly:

- **STT / VAD Track (`app/voice/stt.py`, owned by Malak):**
  - Call `await session.on_user_started_speaking()` when VAD detects user voice → immediately aborts TTS (`tts_cancelled`).
  - Call `await session.on_stt_transcript_final(transcript, selected_entity_id=..., rag_responder=...)` when STT produces a final transcript.
- **Anatomy RAG Track (Issue #2, `/api/v1/tutor/ask`):**
  - Call `await session.speak_rag_stream(token_stream_factory, highlight_entity_ids, preview_text)` with any `AsyncIterator[str]` LLM token stream.
