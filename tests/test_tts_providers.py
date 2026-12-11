"""Unit tests for PCM alignment, Mock, Kokoro ONNX, Deepgram Aura-2, and ElevenLabs adapters."""

from __future__ import annotations

import asyncio
import io
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.voice.protocol import BYTES_PER_SAMPLE, MAX_CHUNK_BYTES, MIN_CHUNK_BYTES, SAMPLE_RATE
from app.voice.tts_base import (
    PcmFrameAligner,
    float32_to_pcm16le,
    pcm16le_duration_ms,
    pcm16le_to_wav_bytes,
)
from app.voice.tts_providers import (
    DeepgramAura2Provider,
    ElevenLabsFlashProvider,
    KokoroLocalTTSProvider,
    MockToneTTSProvider,
)

MODEL_DIR = Path("/home/antigravity/medverse_sandbox/data/models/tts")


def test_pcm_frame_aligner_handles_arbitrary_odd_network_splits() -> None:
    aligner = PcmFrameAligner(chunk_bytes=1440)
    source = bytes(range(256)) * 20  # 5120 bytes (even)
    # Feed chaotic odd-sized byte slices simulating chunked HTTP/TCP packets
    slices = [1, 3, 7, 15, 777, 1441, 2, 999, 1875]
    assert sum(slices) == len(source)

    out_frames: list[bytes] = []
    pos = 0
    for size in slices:
        out_frames.extend(aligner.feed(source[pos : pos + size]))
        pos += size
    tail = aligner.flush()
    if tail:
        out_frames.append(tail)

    assert all(len(f) % BYTES_PER_SAMPLE == 0 for f in out_frames)
    assert all(len(f) == 1440 for f in out_frames[:-1])
    assert b"".join(out_frames) == source


def test_float32_to_pcm16le_resampling_and_wav_roundtrip() -> None:
    # 0.1 s at 48 kHz -> should resample cleanly to 2400 samples @ 24 kHz (4800 bytes)
    t = np.arange(4800, dtype=np.float32) / 48000.0
    sine_48k = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm = float32_to_pcm16le(sine_48k, src_rate=48000)
    assert len(pcm) == 4800
    assert pcm16le_duration_ms(len(pcm)) == 100

    wav_bytes = pcm16le_to_wav_bytes(pcm)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnframes() == 2400


@pytest.mark.asyncio
async def test_mock_provider_streams_and_cancels_immediately() -> None:
    provider = MockToneTTSProvider(chunk_bytes=1440, frame_delay_s=0.01)
    cancel_event = asyncio.Event()

    frames: list[bytes] = []
    async for frame in provider.synthesize_stream(
        "The hippocampus consolidates memory.", cancel_event
    ):
        frames.append(frame)
        if len(frames) == 3:
            cancel_event.set()

    assert len(frames) == 3
    assert all(len(f) % 2 == 0 and MIN_CHUNK_BYTES <= len(f) <= MAX_CHUNK_BYTES for f in frames)


@pytest.mark.asyncio
async def test_deepgram_aura2_provider_request_and_stream_alignment() -> None:
    captured: dict[str, object] = {}
    pcm_payload = b"\x01\x02" * 2000  # 4000 bytes

    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            # Intentionally yield odd-sized TCP chunks
            yield pcm_payload[:501]
            yield pcm_payload[501:1999]
            yield pcm_payload[1999:]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = request.content.decode("utf-8")
        return httpx.Response(200, stream=_ChunkedStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    provider = DeepgramAura2Provider(
        api_key="dg-test-key",
        model="aura-2-thalia-en",
        chunk_bytes=1440,
        http_client=client,
    )

    frames = [f async for f in provider.synthesize_stream("Precentral gyrus.", asyncio.Event())]
    await client.aclose()

    assert "encoding=linear16" in str(captured["url"])
    assert "sample_rate=24000" in str(captured["url"])
    assert "container=none" in str(captured["url"])
    assert captured["auth"] == "Token dg-test-key"
    assert '"Precentral gyrus."' in str(captured["body"])
    assert all(len(f) % 2 == 0 for f in frames)
    assert b"".join(frames) == pcm_payload


@pytest.mark.asyncio
async def test_elevenlabs_flash_provider_request_and_cancel() -> None:
    captured: dict[str, object] = {}
    pcm_payload = b"\x10\x20" * 3000  # 6000 bytes

    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for offset in range(0, len(pcm_payload), 751):
                yield pcm_payload[offset : offset + 751]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("xi-api-key")
        captured["body"] = request.content.decode("utf-8")
        return httpx.Response(200, stream=_ChunkedStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    provider = ElevenLabsFlashProvider(
        api_key="el-test-key",
        voice_id="voice123",
        model_id="eleven_flash_v2_5",
        chunk_bytes=1440,
        http_client=client,
    )

    # Full stream verification
    frames = [f async for f in provider.synthesize_stream("Cerebellum.", asyncio.Event())]
    assert "/voice123/stream" in str(captured["url"])
    assert "output_format=pcm_24000" in str(captured["url"])
    assert captured["api_key"] == "el-test-key"
    assert "eleven_flash_v2_5" in str(captured["body"])
    assert b"".join(frames) == pcm_payload

    # Cooperative cancel mid-stream verification
    cancel_ev = asyncio.Event()
    cancelled_frames: list[bytes] = []
    async for f in provider.synthesize_stream("Cerebellum.", cancel_ev):
        cancelled_frames.append(f)
        if len(cancelled_frames) == 2:
            cancel_ev.set()
    await client.aclose()
    assert len(cancelled_frames) == 2


@pytest.mark.asyncio
async def test_kokoro_local_neural_provider_synthesizes_real_24khz_pcm16() -> None:
    model_path = MODEL_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = MODEL_DIR / "voices-v1.0.bin"
    assert model_path.exists(), f"Kokoro INT8 model missing at {model_path}"
    assert voices_path.exists(), f"Kokoro voices missing at {voices_path}"

    provider = KokoroLocalTTSProvider(
        model_path=model_path,
        voices_path=voices_path,
        voice="af_heart",
        chunk_bytes=1440,
    )
    await provider.warmup()

    frames = [
        f
        async for f in provider.synthesize_stream(
            "The hippocampus consolidates declarative memory.",
            asyncio.Event(),
        )
    ]
    assert len(frames) >= 15
    assert all(len(f) % 2 == 0 for f in frames)
    assert all(len(f) <= MAX_CHUNK_BYTES for f in frames)

    raw = b"".join(frames)
    samples = np.frombuffer(raw, dtype="<i2")
    # Real neural voice must have non-trivial acoustic energy (not silence)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 500.0, f"Unexpectedly silent Kokoro output: rms={rms}"
