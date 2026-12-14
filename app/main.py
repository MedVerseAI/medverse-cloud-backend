import asyncio
import json
import os
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(override=True)

from app.stt_service import LocalWhisperSTT, get_active_model_name
from app.vocab_loader import load_anatomy_keyterms

app = FastAPI(title="MedVerse Real-Time Voice Backend (STT Module)")
app.mount("/static", StaticFiles(directory="static"), name="static")

ANATOMY_KEYTERMS = load_anatomy_keyterms("data/manifest.json")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "stt_model": get_active_model_name(),
        "language": os.getenv("STT_LANGUAGE", "auto"),
        "boosted_terms_count": len(ANATOMY_KEYTERMS),
        "sample_terms": ANATOMY_KEYTERMS[:10],
    }


@app.websocket("/api/v1/tutor/voice")
async def voice_endpoint(websocket: WebSocket):
    await websocket.accept()
    language = os.getenv("STT_LANGUAGE", "auto")
    stt = LocalWhisperSTT(keyterms=ANATOMY_KEYTERMS, language=language)

    try:
        await stt.connect()
        await websocket.send_json({
            "type": "session_ready",
            "language": language,
            "boosted_terms": len(ANATOMY_KEYTERMS),
        })
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close()
        return

    receiver_task = asyncio.create_task(stt.receive_events(websocket))

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"]:
                await stt.send_audio(message["bytes"])
            elif "text" in message and message["text"]:
                ctrl = json.loads(message["text"])
                if ctrl.get("type") == "end_of_speech":
                    await stt.finalize_utterance()
                elif ctrl.get("type") == "selected_entity":
                    await websocket.send_json({
                        "type": "context_ack",
                        "selected_entity_id": ctrl.get("selected_entity_id"),
                    })
    except WebSocketDisconnect:
        pass
    finally:
        receiver_task.cancel()
        await stt.close()