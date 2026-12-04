"""WebSocket endpoint ``/api/v1/tutor/voice`` for real-time streaming TTS and barge-in."""

from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.voice.protocol import (
    SpeakMockRagMessage,
    SpeakTextMessage,
    TtsCancelMessage,
    parse_client_message,
)
from app.voice.session import VoiceSession

logger = logging.getLogger(__name__)

router = APIRouter(tags=["voice"])


@router.websocket("/api/v1/tutor/voice")
async def tutor_voice_websocket(websocket: WebSocket) -> None:
    """Bidirectional voice WebSocket streaming 24 kHz mono ``pcm_s16le`` binary audio frames."""
    await websocket.accept()

    tts_service = websocket.app.state.tts_service
    manifest_index = websocket.app.state.manifest_index
    settings = websocket.app.state.settings

    session = VoiceSession(
        transport=websocket,
        tts_service=tts_service,
        manifest_index=manifest_index,
        mock_rag_token_delay_ms=settings.mock_rag_token_delay_ms,
    )

    try:
        while True:
            incoming = await websocket.receive()
            msg_type = incoming.get("type")
            if msg_type == "websocket.disconnect":
                break

            raw_text = incoming.get("text")
            if raw_text is None:
                # Binary uplink frames are reserved for Malak's future STT audio stream
                # (app/voice/stt.py). Ignore gracefully for now.
                continue

            try:
                command = parse_client_message(raw_text)
            except ValidationError as exc:
                await session.send_error(f"Invalid control message: {exc.errors()[0]['msg']}")
                continue

            if isinstance(command, SpeakTextMessage):
                await session.speak_text(
                    text=command.text,
                    selected_entity_id=command.selected_entity_id,
                )
            elif isinstance(command, SpeakMockRagMessage):
                await session.speak_mock_rag(command.topic)
            elif isinstance(command, TtsCancelMessage):
                await session.cancel_current(target_utterance_id=command.utterance_id)
    except WebSocketDisconnect:
        logger.debug("Voice WebSocket client disconnected cleanly.")
    finally:
        await session.close()
