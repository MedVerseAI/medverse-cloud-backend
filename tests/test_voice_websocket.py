"""End-to-end WebSocket protocol, barge-in cancellation, and STT/RAG seam tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.voice.mock_rag import MOCK_RAG_SCENARIOS, ManifestEntityIndex
from app.voice.protocol import CHANNELS, ENCODING, MAX_CHUNK_BYTES, SAMPLE_RATE
from app.voice.session import VoiceSession
from app.voice.tts_providers import MockToneTTSProvider
from app.voice.tts_service import TtsService


def _make_test_app(*, frame_delay_s: float = 0.0, token_delay_ms: int = 0):
    settings = Settings(
        tts_provider="mock",
        warmup_on_startup=False,
        mock_rag_token_delay_ms=token_delay_ms,
    )
    provider = MockToneTTSProvider(chunk_bytes=1440, frame_delay_s=frame_delay_s)
    return create_app(settings=settings, tts_provider=provider)


def test_health_and_root_html_endpoints() -> None:
    app = _make_test_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["ready"] is True
        assert body["tts_provider"] == "mock"
        assert body["audio_format"]["sample_rate"] == SAMPLE_RATE
        assert body["audio_format"]["encoding"] == ENCODING
        assert body["audio_format"]["channels"] == CHANNELS

        page = client.get("/")
        assert page.status_code == 200
        assert "MedVerse AI — Real-Time Streaming TTS Player" in page.text


def test_websocket_speak_text_full_lifecycle() -> None:
    app = _make_test_app()
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/tutor/voice") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "speak_text",
                        "text": "The **hippocampus** (`rHipp_L`) coordinates memory.",
                        "selected_entity_id": "brainnetome:215",
                    }
                )
            )

            start_evt = json.loads(ws.receive_text())
            assert start_evt["type"] == "tts_start"
            assert start_evt["utterance_id"] == "u1"
            assert start_evt["sample_rate"] == SAMPLE_RATE
            assert start_evt["channels"] == CHANNELS
            assert start_evt["encoding"] == ENCODING
            assert start_evt["highlight_entity_ids"] == ["brainnetome:215"]
            assert "**" not in start_evt["text"]

            binary_frames: list[bytes] = []
            end_evt = None
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    frame = msg["bytes"]
                    assert len(frame) % 2 == 0
                    assert 0 < len(frame) <= MAX_CHUNK_BYTES
                    binary_frames.append(frame)
                elif msg.get("text") is not None:
                    end_evt = json.loads(msg["text"])
                    break

            assert end_evt is not None
            assert end_evt["type"] == "tts_end"
            assert end_evt["utterance_id"] == "u1"
            assert end_evt["chunks_sent"] == len(binary_frames)
            assert end_evt["total_audio_ms"] > 0
            assert end_evt["ttfa_ms"] >= 0


@pytest.mark.parametrize("topic", ["hippocampus", "precentral_gyrus", "cerebellum", "spine"])
def test_websocket_speak_mock_rag_all_topics(topic: str) -> None:
    app = _make_test_app(token_delay_ms=1)
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/tutor/voice") as ws:
            ws.send_text(json.dumps({"type": "speak_mock_rag", "topic": topic}))

            start_evt = json.loads(ws.receive_text())
            assert start_evt["type"] == "tts_start"
            expected_ids = MOCK_RAG_SCENARIOS[topic].highlight_entity_ids
            assert start_evt["highlight_entity_ids"] == expected_ids
            assert "**" not in start_evt["text"]

            chunk_count = 0
            end_evt = None
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    assert len(msg["bytes"]) % 2 == 0
                    chunk_count += 1
                elif msg.get("text") is not None:
                    end_evt = json.loads(msg["text"])
                    break

            assert chunk_count > 5
            assert end_evt is not None
            assert end_evt["type"] == "tts_end"
            assert end_evt["chunks_sent"] == chunk_count


def test_websocket_instant_barge_in_cancel() -> None:
    # Slow pacing guarantees utterance is mid-stream when tts_cancel arrives
    app = _make_test_app(frame_delay_s=0.025, token_delay_ms=0)
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/tutor/voice") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "speak_text",
                        "text": (
                            "The precentral gyrus controls voluntary motor activity across the "
                            "entire contralateral body, including face, upper limb, and trunk."
                        ),
                    }
                )
            )

            start_evt = json.loads(ws.receive_text())
            assert start_evt["type"] == "tts_start"
            utterance_id = start_evt["utterance_id"]

            # Receive first 2 PCM frames, then immediately barge in
            received_chunks = 0
            while received_chunks < 2:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    received_chunks += 1

            ws.send_text(json.dumps({"type": "tts_cancel", "utterance_id": utterance_id}))

            final_evt = None
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    received_chunks += 1
                elif msg.get("text") is not None:
                    final_evt = json.loads(msg["text"])
                    break

            assert final_evt is not None
            assert final_evt["type"] == "tts_cancelled"
            assert final_evt["utterance_id"] == utterance_id
            # Should abort far short of a full ~100-chunk stream
            assert received_chunks < 25


def test_websocket_invalid_message_returns_tts_error_and_stays_open() -> None:
    app = _make_test_app()
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/tutor/voice") as ws:
            ws.send_text('{"type": "unknown_cmd"}')
            err_evt = json.loads(ws.receive_text())
            assert err_evt["type"] == "tts_error"

            # Connection remains healthy for subsequent valid messages
            ws.send_text(json.dumps({"type": "speak_text", "text": "Pons and medulla."}))
            start_evt = json.loads(ws.receive_text())
            assert start_evt["type"] == "tts_start"


@pytest.mark.asyncio
async def test_voice_session_stt_and_rag_integration_seams() -> None:
    """Verify Malak's STT barge-in hook and Issue #2 RAG stream hook work cleanly."""
    events: list[dict[str, object]] = []
    binary_frames: list[bytes] = []

    class _FakeTransport:
        async def send_text(self, data: str) -> None:
            events.append(json.loads(data))

        async def send_bytes(self, data: bytes) -> None:
            binary_frames.append(data)

    provider = MockToneTTSProvider(chunk_bytes=1440, frame_delay_s=0.015)
    tts_service = TtsService(provider=provider)
    session = VoiceSession(
        transport=_FakeTransport(),
        tts_service=tts_service,
        manifest_index=ManifestEntityIndex({}),
    )

    # 1. Simulate RAG token stream triggered by STT final transcript
    async def _fake_rag(
        transcript: str,
        selected_entity_id: str | None,
        cancel_ev: asyncio.Event,
    ) -> AsyncIterator[str]:
        for word in f"Answering {transcript} for {selected_entity_id}. ".split(" "):
            if cancel_ev.is_set():
                return
            yield word + " "
            await asyncio.sleep(0.005)

    u1 = await session.on_stt_transcript_final(
        "explain cerebellum",
        selected_entity_id="bodyparts3d:FJ1781",
        rag_responder=_fake_rag,
        highlight_entity_ids=["bodyparts3d:FJ1781", "bodyparts3d:FJ1830"],
    )
    assert u1 == "u1"
    await asyncio.sleep(0.08)

    # 2. Simulate user starting to speak (VAD / STT barge-in)
    cancelled_id = await session.on_user_started_speaking()
    assert cancelled_id == "u1"
    await session.close()

    event_types = [e["type"] for e in events]
    assert "tts_start" in event_types
    assert "tts_cancelled" in event_types
    assert len(binary_frames) >= 1


def test_websocket_resolves_fma_ontology_id_bilaterally_from_manifest() -> None:
    app = _make_test_app()
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/tutor/voice") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "type": "speak_text",
                        "text": "The cerebellum coordinates balance.",
                        "selected_entity_id": "FMA67944",
                    }
                )
            )
            start_evt = json.loads(ws.receive_text())
            assert start_evt["type"] == "tts_start"
            assert sorted(start_evt["highlight_entity_ids"]) == [
                "bodyparts3d:FJ1781",
                "bodyparts3d:FJ1830",
            ]

