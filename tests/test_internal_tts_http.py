"""Tests for POST /internal/tts/stream, /health, /readyz, disconnect cleanup, and Docker env."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.voice.protocol import BYTES_PER_SAMPLE, CHANNELS, ENCODING, SAMPLE_RATE
from app.voice.tts_providers import KokoroLocalTTSProvider, MockToneTTSProvider

MODEL_DIR = Path("/home/antigravity/medverse_sandbox/data/models/tts")


def _make_app(*, frame_delay_s: float = 0.0, warmup: bool = False):
    settings = Settings(tts_provider="mock", warmup_on_startup=warmup)
    provider = MockToneTTSProvider(chunk_bytes=1440, frame_delay_s=frame_delay_s)
    return create_app(settings=settings, tts_provider=provider), provider


def test_health_and_readyz_when_ready_and_not_ready() -> None:
    app, _ = _make_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["status"] == "ok"
        assert health_body["ready"] is True
        assert health_body["provider_ready"] is True
        assert health_body["tts_provider"] == "mock"

        readyz = client.get("/readyz")
        assert readyz.status_code == 200
        assert readyz.json() == {
            "status": "ready",
            "ready": True,
            "provider_ready": True,
            "tts_provider": "mock",
        }

        # Simulate pre-warmup / unloaded state -> /readyz must return 503
        app.state.ready = False
        not_ready = client.get("/readyz")
        assert not_ready.status_code == 503
        assert not_ready.json()["ready"] is False
        assert not_ready.json()["status"] == "not_ready"

        # Internal TTS stream must also reject with 503 when not ready
        stream_503 = client.post("/internal/tts/stream", json={"text": "Hippocampus."})
        assert stream_503.status_code == 503


def test_internal_tts_stream_headers_pcm_alignment_markdown_and_overrides() -> None:
    app, provider = _make_app()
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/internal/tts/stream",
            json={
                "text": "### **Hippocampus**\nInspect `rHipp_L` and vertebrae `C1-C7` via [Atlas](https://example.com).",
                "voice": "af_bella",
                "speed": 1.15,
            },
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("audio/pcm")
            assert resp.headers["x-audio-sample-rate"] == str(SAMPLE_RATE)
            assert resp.headers["x-audio-channels"] == str(CHANNELS)
            assert resp.headers["x-audio-encoding"] == ENCODING
            assert resp.headers["x-tts-provider"] == "mock"

            chunks = [chunk for chunk in resp.iter_bytes() if chunk]

    assert len(chunks) >= 5
    total_pcm = b"".join(chunks)
    assert len(total_pcm) > 0
    assert len(total_pcm) % BYTES_PER_SAMPLE == 0
    assert all(len(c) % BYTES_PER_SAMPLE == 0 for c in chunks)

    # Confirm markdown stripping + medical pronunciation lexicon were reused
    spoken_combined = " ".join(provider.last_texts)
    assert "**" not in spoken_combined
    assert "###" not in spoken_combined
    assert "`" not in spoken_combined
    assert "https://" not in spoken_combined
    assert "left rostral hippocampus" in spoken_combined
    assert "C 1 through C 7" in spoken_combined
    assert provider.last_voice == "af_bella"
    assert provider.last_speed == 1.15


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "    \n\t  "},
        {"text": "**** ### ``"},
        {"text": "Valid text", "speed": 0.2},
        {"text": "Valid text", "speed": 2.5},
        {"text": "Valid text", "voice": ""},
    ],
)
def test_internal_tts_stream_validation_errors_return_422(payload: dict[str, object]) -> None:
    app, _ = _make_app()
    with TestClient(app) as client:
        resp = client.post("/internal/tts/stream", json=payload)
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_internal_tts_stream_cancels_on_client_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify synthesis aborts cleanly when Request.is_disconnected() triggers mid-stream."""
    from starlette.requests import Request

    app, provider = _make_app(frame_delay_s=0.01)
    call_count = 0

    async def _fake_is_disconnected(self: Request) -> bool:
        nonlocal call_count
        call_count += 1
        # Disconnect right after the 2nd chunk is checked
        return call_count >= 2

    monkeypatch.setattr(Request, "is_disconnected", _fake_is_disconnected)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/internal/tts/stream",
                json={
                    "text": (
                        "The precentral gyrus controls voluntary motor movement across the "
                        "contralateral body, including the face, upper limb, and trunk."
                    )
                },
            ) as resp:
                assert resp.status_code == 200
                received = [c async for c in resp.aiter_bytes() if c]

    assert len(received) <= 2
    assert provider.was_cancelled is True


def test_kokoro_model_path_env_overrides_and_int8_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_settings = Settings()
    assert default_settings.kokoro_model_file == "kokoro-v1.0.int8.onnx"
    assert default_settings.resolved_kokoro_model_path.name == "kokoro-v1.0.int8.onnx"

    monkeypatch.setenv("KOKORO_MODEL_PATH", "/app/models/kokoro-v1.0.int8.onnx")
    monkeypatch.setenv("KOKORO_VOICES_PATH", "/app/models/voices-v1.0.bin")
    settings = Settings()
    assert settings.resolved_kokoro_model_path == Path("/app/models/kokoro-v1.0.int8.onnx")
    assert settings.resolved_kokoro_voices_path == Path("/app/models/voices-v1.0.bin")


def test_kokoro_default_threads_uses_cpu_count_without_low_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.voice.tts_providers.os.cpu_count", lambda: 10)
    provider = KokoroLocalTTSProvider(
        model_path=MODEL_DIR / "kokoro-v1.0.int8.onnx",
        voices_path=MODEL_DIR / "voices-v1.0.bin",
        num_threads=None,
    )
    assert provider.num_threads == 10

    monkeypatch.setattr("app.voice.tts_providers.os.cpu_count", lambda: None)
    fallback_provider = KokoroLocalTTSProvider(
        model_path=MODEL_DIR / "kokoro-v1.0.int8.onnx",
        voices_path=MODEL_DIR / "voices-v1.0.bin",
        num_threads=None,
    )
    assert fallback_provider.num_threads == 4


def test_internal_tts_stream_real_kokoro_and_readyz_warmup() -> None:
    """End-to-end verification with real Kokoro-82M INT8 ONNX warmup + HTTP PCM streaming."""
    model_path = MODEL_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = MODEL_DIR / "voices-v1.0.bin"
    assert model_path.exists(), f"Missing Kokoro INT8 model at {model_path}"
    assert voices_path.exists(), f"Missing Kokoro voices at {voices_path}"

    provider = KokoroLocalTTSProvider(
        model_path=model_path,
        voices_path=voices_path,
        voice="af_heart",
        chunk_bytes=1440,
    )
    # Before lifespan warmup, Kokoro provider is not loaded yet
    assert provider.is_ready is False
    assert len(provider.warmup_sentence.split()) >= 8

    settings = Settings(tts_provider="kokoro", warmup_on_startup=True)
    app = create_app(settings=settings, tts_provider=provider)

    with TestClient(app) as client:
        # Warmup ran during lifespan -> /readyz must be 200 and provider.is_ready True
        assert provider.is_ready is True
        assert client.get("/readyz").status_code == 200

        with client.stream(
            "POST",
            "/internal/tts/stream",
            json={"text": "The **cerebellum** (`FMA67944`) coordinates posture and balance."},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["x-tts-provider"] == "kokoro"
            assert resp.headers["x-audio-sample-rate"] == "24000"
            raw_pcm = resp.read()

    assert len(raw_pcm) > 24000
    assert len(raw_pcm) % BYTES_PER_SAMPLE == 0
    samples = np.frombuffer(raw_pcm, dtype="<i2")
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 500.0
    assert asyncio.get_event_loop_policy() is not None
