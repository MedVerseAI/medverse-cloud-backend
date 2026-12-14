import asyncio
import os
import site
import sys
import sysconfig
import time
from pathlib import Path

import av
import numpy as np
from dotenv import load_dotenv

_DLL_DIR_HANDLES: list[object] = []


def _register_windows_cuda_dlls() -> None:
    """Register NVIDIA cuBLAS/cuDNN DLL dirs on Windows before importing CTranslate2."""
    if os.name != "nt":
        return

    site_roots: list[Path] = []
    try:
        site_roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_roots.append(Path(user_site))
    except Exception:
        pass
    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        site_roots.append(Path(purelib))
    site_roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    seen_dirs: set[Path] = set()
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]

    for root in site_roots:
        for rel in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_runtime/bin"):
            dll_dir = (root / rel).resolve()
            if dll_dir.is_dir() and dll_dir not in seen_dirs:
                seen_dirs.add(dll_dir)
                if hasattr(os, "add_dll_directory"):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_dir)))
                dll_str = str(dll_dir)
                if dll_str not in path_parts:
                    path_parts.insert(0, dll_str)

    cuda_toolkit_root = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA")
    if cuda_toolkit_root.is_dir():
        for bin_dir in sorted(cuda_toolkit_root.glob("v12*/bin"), reverse=True):
            dll_dir = bin_dir.resolve()
            if dll_dir.is_dir() and dll_dir not in seen_dirs:
                seen_dirs.add(dll_dir)
                if hasattr(os, "add_dll_directory"):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_dir)))
                dll_str = str(dll_dir)
                if dll_str not in path_parts:
                    path_parts.insert(0, dll_str)

    if seen_dirs:
        os.environ["PATH"] = os.pathsep.join(path_parts)


_register_windows_cuda_dlls()

import ctranslate2  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from app.vocab_loader import ARABIC_COMMAND_TERMS  # noqa: E402

load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CUSTOM_MODEL_DIRNAME = "custom_medical_whisper_ct2"


def _resolve_model_path() -> tuple[str, str]:
    """Return (model_path_or_id, display_name), preferring local fine-tuned CTranslate2 dir."""
    for candidate in (PROJECT_ROOT / CUSTOM_MODEL_DIRNAME, Path(CUSTOM_MODEL_DIRNAME)):
        if candidate.is_dir() and (candidate / "model.bin").is_file():
            return str(candidate.resolve()), CUSTOM_MODEL_DIRNAME

    configured = os.getenv("LOCAL_WHISPER_MODEL", "small").strip() or "small"
    return configured, configured


MODEL_PATH, ACTIVE_MODEL_NAME = _resolve_model_path()
IS_CUSTOM_MODEL = ACTIVE_MODEL_NAME == CUSTOM_MODEL_DIRNAME


def _warmup_model(model: WhisperModel) -> float:
    """Warm encoder, language detector, Silero VAD, and beam_size=2 decoder at startup."""
    t0 = time.perf_counter()
    silence = np.zeros(8000, dtype=np.float32)
    try:
        model.detect_language(
            audio=silence,
            vad_filter=False,
            language_detection_segments=1,
        )
    except Exception:
        pass
    segments, _ = model.transcribe(
        silence,
        language="ar",
        task="transcribe",
        beam_size=2,
        best_of=1,
        temperature=0.0,
        without_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
    )
    list(segments)
    return round((time.perf_counter() - t0) * 1000, 1)


def _load_whisper_model(model_path: str) -> tuple[WhisperModel, str]:
    """Auto-select CUDA float16 when available, falling back cleanly to CPU int8."""
    if ctranslate2.get_cuda_device_count() > 0:
        try:
            model = WhisperModel(model_path, device="cuda", compute_type="float16")
            warmup_ms = _warmup_model(model)
            print(f"[STT] Loaded '{ACTIVE_MODEL_NAME}' on CUDA (float16) — warmup {warmup_ms} ms")
            return model, "cuda"
        except Exception as exc:
            print(f"[STT] CUDA load failed ({exc}); falling back to CPU (int8)")

    model = WhisperModel(
        model_path,
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
    )
    warmup_ms = _warmup_model(model)
    print(f"[STT] Loaded '{ACTIVE_MODEL_NAME}' on CPU (int8) — warmup {warmup_ms} ms")
    return model, "cpu"


_WHISPER_MODEL, ACTIVE_DEVICE = _load_whisper_model(MODEL_PATH)


def get_active_model_name() -> str:
    """Return the active local Whisper model name for status reporting."""
    return ACTIVE_MODEL_NAME


def get_active_device() -> str:
    """Return the active inference device ('cuda' or 'cpu')."""
    return ACTIVE_DEVICE


class LocalWhisperSTT:
    """Local offline multilingual STT using Faster-Whisper (English + MSA & Egyptian Arabic)."""

    CUSTOM_AR_PROMPT = (
        "وريني الـ brain والـ hippocampus والـ amygdala، "
        "القلب، المعدة، الكبد، الرئتين، المخ، المخيخ."
    )
    CUSTOM_EN_PROMPT = (
        "Medical anatomy: brain, hippocampus, amygdala, cerebellum, "
        "aorta, clavicle, scapula, sternum."
    )
    MAX_PROMPT_EN_TOKENS = 48
    MAX_PROMPT_TOKENS = 95
    MAX_HOTWORD_EN_TOKENS = 50
    MAX_HOTWORD_TOKENS = 95

    def __init__(self, keyterms: list[str], language: str = "auto"):
        self.keyterms = keyterms
        lang_clean = (language or "").strip().lower()
        self.language_setting = lang_clean or "auto"
        self.whisper_language: str | None = None if self.language_setting == "auto" else self.language_setting
        self.audio_buffer = bytearray()
        self.client_ws = None
        self.running = False
        self._initial_prompt, self._hotwords = self._build_prompt_and_hotwords()

    def _clean_terms(self, raw_terms: list[str]) -> list[str]:
        cleaned_list: list[str] = []
        seen: set[str] = set()
        for term in raw_terms:
            cleaned = "".join(ch for ch in str(term) if ch.isalpha() or ch in (" ", "-"))
            cleaned = " ".join(cleaned.split()).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                cleaned_list.append(cleaned)
        return cleaned_list

    def _count_tokens(self, text: str) -> int:
        tokenizer = getattr(_WHISPER_MODEL, "hf_tokenizer", None)
        if tokenizer is not None:
            return len(tokenizer.encode(text).ids)
        return max(1, len(text) // 4)

    def _build_prompt_and_hotwords(self) -> tuple[str | None, str | None]:
        """Pack bilingual English + Arabic anatomical terms within Whisper's prompt token budget."""
        if IS_CUSTOM_MODEL:
            return self.CUSTOM_AR_PROMPT, None

        en_cleaned = self._clean_terms(self.keyterms)
        ar_cleaned = self._clean_terms(ARABIC_COMMAND_TERMS)
        if not en_cleaned and not ar_cleaned:
            return None, None

        short_terms = [t for t in en_cleaned if len(t.split()) <= 3]
        long_terms = [t for t in en_cleaned if len(t.split()) > 3]
        step = max(1, len(short_terms) // 60) if short_terms else 1
        ordered_en = (
            short_terms[::step]
            + [t for i, t in enumerate(short_terms) if i % step != 0]
            + long_terms
        )

        prefix = "Medical anatomy commands (English / Arabic): "
        prompt_terms: list[str] = []
        en_idx = 0
        while en_idx < len(ordered_en):
            candidate = prefix + ", ".join(prompt_terms + [ordered_en[en_idx]]) + "."
            if self._count_tokens(candidate) <= self.MAX_PROMPT_EN_TOKENS:
                prompt_terms.append(ordered_en[en_idx])
                en_idx += 1
            else:
                break

        ar_idx = 0
        while ar_idx < len(ar_cleaned):
            candidate = prefix + ", ".join(prompt_terms + [ar_cleaned[ar_idx]]) + "."
            if self._count_tokens(candidate) <= self.MAX_PROMPT_TOKENS:
                prompt_terms.append(ar_cleaned[ar_idx])
                ar_idx += 1
            else:
                break
        initial_prompt = (prefix + ", ".join(prompt_terms) + ".") if prompt_terms else None

        hotword_terms: list[str] = []
        while en_idx < len(ordered_en):
            candidate = ", ".join(hotword_terms + [ordered_en[en_idx]])
            if self._count_tokens(candidate) <= self.MAX_HOTWORD_EN_TOKENS:
                hotword_terms.append(ordered_en[en_idx])
                en_idx += 1
            else:
                break

        while ar_idx < len(ar_cleaned):
            candidate = ", ".join(hotword_terms + [ar_cleaned[ar_idx]])
            if self._count_tokens(candidate) <= self.MAX_HOTWORD_TOKENS:
                hotword_terms.append(ar_cleaned[ar_idx])
                ar_idx += 1
            else:
                break
        hotwords = ", ".join(hotword_terms) if hotword_terms else None
        return initial_prompt, hotwords

    @staticmethod
    def _preprocess_audio(audio_np: np.ndarray) -> np.ndarray:
        """Remove DC offset and gently peak-normalize quiet microphone audio."""
        centered = audio_np - float(np.mean(audio_np))
        peak = float(np.max(np.abs(centered)))
        if peak > 0.01:
            gain = min(0.9 / peak, 8.0)
            if gain > 1.05:
                centered = np.clip(centered * gain, -1.0, 1.0)
        return centered.astype(np.float32, copy=False)

    def _resolve_utterance_language(self, audio_np: np.ndarray) -> str:
        """Bias mixed Egyptian Arabic + English speech to 'ar' so Arabic isn't translated."""
        if self.whisper_language is not None:
            return self.whisper_language

        try:
            detected_lang, _detected_prob, all_probs = _WHISPER_MODEL.detect_language(
                audio=audio_np,
                vad_filter=False,
                language_detection_segments=1,
            )
            probs_map = dict(all_probs)
            ar_prob = float(probs_map.get("ar", 0.0))
            en_prob = float(probs_map.get("en", 0.0))

            if detected_lang == "ar" or ar_prob >= 0.15 or (en_prob < 0.85 and ar_prob >= 0.08):
                return "ar"
            if detected_lang == "en" or en_prob >= ar_prob:
                return "en"
            return detected_lang or "ar"
        except Exception:
            return "ar"

    def _transcribe_array_sync(self, audio_np: np.ndarray) -> str:
        if len(audio_np) < 16000 * 0.3:
            return ""

        audio_np = self._preprocess_audio(audio_np)
        selected_lang = self._resolve_utterance_language(audio_np)

        if IS_CUSTOM_MODEL:
            prompt = self.CUSTOM_AR_PROMPT if selected_lang == "ar" else self.CUSTOM_EN_PROMPT
        else:
            prompt = self._initial_prompt

        segments, _ = _WHISPER_MODEL.transcribe(
            audio_np,
            language=selected_lang,
            task="transcribe",
            initial_prompt=prompt,
            hotwords=self._hotwords,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            beam_size=2,
            best_of=1,
            temperature=0.0,
            repetition_penalty=1.05,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def _transcribe_sync(self, pcm_bytes: bytes) -> str:
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return self._transcribe_array_sync(audio_np)

    def transcribe_audio_file(self, audio_path: str) -> tuple[str, float]:
        """Decode an audio file to 16kHz mono float32 and transcribe offline."""
        with av.open(audio_path) as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            chunks = [
                rframe.to_ndarray().reshape(-1)
                for frame in container.decode(audio=0)
                for rframe in resampler.resample(frame)
            ]
        if not chunks:
            return "", 0.0

        audio_np = np.concatenate(chunks).astype(np.float32) / 32768.0
        t0 = time.perf_counter()
        transcript = self._transcribe_array_sync(audio_np)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return transcript, latency_ms

    async def connect(self):
        self.audio_buffer.clear()
        self.running = True

    async def send_audio(self, pcm_bytes: bytes):
        if self.running:
            self.audio_buffer.extend(pcm_bytes)

    async def finalize_utterance(self):
        """Transcribe accumulated audio in a worker thread when End of Speech arrives."""
        if not self.audio_buffer or not self.client_ws:
            return

        pcm_snapshot = bytes(self.audio_buffer)
        self.audio_buffer.clear()

        t0 = time.perf_counter()
        transcript = await asyncio.to_thread(self._transcribe_sync, pcm_snapshot)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        if transcript and self.client_ws:
            try:
                await self.client_ws.send_json({
                    "type": "user_transcript",
                    "text": transcript,
                    "is_final": True,
                    "latency_ms": latency_ms,
                })
            except Exception:
                pass

    async def receive_events(self, client_ws):
        self.client_ws = client_ws
        try:
            while self.running:
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass

    async def close(self):
        self.running = False
        self.audio_buffer.clear()


DeepgramStreamingSTT = LocalWhisperSTT
