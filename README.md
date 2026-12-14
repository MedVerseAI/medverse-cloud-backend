# medverse-cloud-backend

Python FastAPI backend and 100% offline bilingual Speech-to-Text (STT) module for MedVerse 3D/VR anatomy navigation.

## Key Features

- **100% Local Offline STT (`faster-whisper` / CTranslate2):** Runs locally with zero cloud STT API dependencies, auto-selecting NVIDIA CUDA (`float16`) when available and falling back to CPU (`int8`).
- **Multilingual + Code-Switched Recognition:** Supports **English**, **Modern Standard Arabic (الفصحى)**, and **Egyptian Arabic / code-switched medical commands** (e.g., `"وريني الـ hippocampus"` or `"اعمل زوم على الـ cerebellum"`).
- **Full Manifest Vocabulary (`data/manifest.json`):** Extracts all **958** anatomical structure labels via `app/vocab_loader.py`, alongside Arabic anatomical mappings for bilingual prompting and dataset synthesis.
- **LoRA Fine-Tuning & Colab Pipeline (`training/`):** Includes an `edge-tts` synthetic bilingual dataset generator and a Google Colab LoRA notebook (`training/finetune_colab.ipynb`) targeting `openai/whisper-small` with CTranslate2 export.
- **Technical Report:** Print-ready architecture and verification report included in [STT_Technical_Report.html](STT_Technical_Report.html).

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Create `.env` from `.env.example`:**
   ```bash
   cp .env.example .env
   ```
   Defaults:
   - `STT_LANGUAGE=auto` (auto-detects English vs. Arabic with code-switch bias; or set `en` / `ar`)
   - `LOCAL_WHISPER_MODEL=small` (automatically overridden if `./custom_medical_whisper_ct2` is present)
3. **Run the FastAPI server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8060
   ```
4. **Open the live demo UI:**
   Visit `http://localhost:8060`.

## API Endpoints

- `GET /` — Live WebSocket microphone demo (`static/index.html`) with bidirectional RTL/LTR transcript rendering.
- `GET /health` — Returns active STT model name, language setting, and `boosted_terms_count` from `data/manifest.json`.
- `WS /api/v1/tutor/voice` — Streams 16 kHz mono 16-bit PCM audio frames and returns `user_transcript` JSON payloads upon `end_of_speech`.

## Custom LoRA Fine-Tuning (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MedVerseAI/medverse-cloud-backend/blob/sandbox/stt-prototype/training/finetune_colab.ipynb)

1. Open the Colab notebook above (`training/finetune_colab.ipynb`) on a **T4 GPU** runtime.
2. Upload `data/manifest.json` when prompted and run all cells to generate bilingual synthetic commands, fine-tune `openai/whisper-small` with PEFT LoRA (`q_proj`, `v_proj`), merge weights, and export CTranslate2 `custom_medical_whisper_ct2.zip`.
3. Unzip `custom_medical_whisper_ct2.zip` and place the `custom_medical_whisper_ct2/` folder in the repository root. The server automatically detects and loads `./custom_medical_whisper_ct2` on startup.
