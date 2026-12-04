# medverse-cloud-backend

Python FastAPI server, Real-Time Streaming TTS pipeline, Voice Session orchestration seam, and upcoming Anatomy RAG & STT APIs.

## Quickstart (Local Real-Time TTS Prototype)

```bash
# 1. Start FastAPI with local Kokoro ONNX neural TTS (zero API keys required)
TTS_PROVIDER=kokoro uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Open the interactive streaming PCM16 test player in your browser
#    http://localhost:8000/
#    Health endpoint: http://localhost:8000/health
#    WebSocket URL:   ws://localhost:8000/api/v1/tutor/voice
```

See [`.env.example`](.env.example) to switch between `kokoro` (local neural), `deepgram` (Aura-2), `elevenlabs` (Flash v2.5), or `mock` (zero-dependency CI tone generator), and see [`docs/VOICE_TTS_API.md`](docs/VOICE_TTS_API.md) for the complete WebSocket wire contract.

## Architecture (Zero-Conflict Layout)

```text
app/
├── main.py                      # FastAPI app (/health, /, WS router, warmup lifespan)
├── config.py                    # Typed pydantic-settings configuration
├── api/
│   └── voice_ws.py              # WS /api/v1/tutor/voice endpoint
└── voice/
    ├── protocol.py              # Shared 24 kHz mono pcm_s16le wire schemas
    ├── pronunciation_lexicon.json # Editable neuroanatomy / spine / FMA / BN lexicon
    ├── text_chunker.py          # Markdown stripper + lexicon + streaming sentence chunker
    ├── tts_base.py              # BaseTTSProvider ABC + PcmFrameAligner + WAV helper
    ├── tts_providers.py         # Kokoro ONNX, Deepgram Aura-2, ElevenLabs Flash, Mock
    ├── mock_rag.py              # Token-by-token simulated RAG using real manifest.json IDs
    ├── tts_service.py           # Chunking + TTS provider orchestrator + TTFA telemetry
    └── session.py               # VoiceSession barge-in & STT/RAG integration seam
tools/
└── tts_test_client.html         # Self-contained Web Audio API streaming PCM16 player
tests/                           # Automated pytest suite (unit, WS, mocked cloud, lexicon)
```

## Running Tests & Linting

```bash
pytest
ruff check app tests
```
