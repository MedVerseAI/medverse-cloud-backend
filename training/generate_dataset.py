import argparse
import asyncio
import csv
import io
import sys
from pathlib import Path

import av
import edge_tts
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.vocab_loader import (  # noqa: E402
    ARABIC_ANATOMY_MAP,
    load_anatomy_keyterms,
    translate_organ_to_arabic,
)

STYLE_SPECS = [
    {
        "style": "en",
        "language": "en",
        "voices": ["en-US-AriaNeural", "en-US-GuyNeural"],
        "templates": [
            "Show me the {organ}",
            "Zoom into the {organ}",
            "Isolate the {organ}",
            "Hide the {organ}",
        ],
    },
    {
        "style": "ar_msa",
        "language": "ar",
        "voices": ["ar-SA-ZariyahNeural", "ar-SA-HamedNeural"],
        "templates": [
            "أظهر لي {organ_ar}",
            "قم بتكبير {organ_ar}",
            "اعزل {organ_ar}",
        ],
    },
    {
        "style": "ar_eg_codeswitch",
        "language": "ar",
        "voices": ["ar-EG-SalmaNeural", "ar-EG-ShakirNeural"],
        "templates": [
            "وريني الـ {organ}",
            "اعمل زوم على الـ {organ}",
            "خبي الـ {organ}",
            "فين مكان الـ {organ}",
            "وريني {organ_ar}",
        ],
    },
]


def _mp3_bytes_to_wav_16k(mp3_bytes: bytes, dest_path: Path) -> None:
    """Decode in-memory MP3 bytes to 16kHz mono PCM WAV without needing ffmpeg."""
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = [
            rframe.to_ndarray().reshape(-1)
            for frame in container.decode(audio=0)
            for rframe in resampler.resample(frame)
        ]
    audio_i16 = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    sf.write(str(dest_path), audio_i16, 16000, subtype="PCM_16")


async def _synthesize_clip(
    sem: asyncio.Semaphore,
    text: str,
    voice: str,
    dest_path: Path,
    audio_format: str,
    retries: int = 3,
) -> bool:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True

    async with sem:
        for attempt in range(1, retries + 1):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice)
                buf = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                if not buf:
                    raise RuntimeError("Empty audio stream returned by edge-tts")

                if audio_format == "wav":
                    await asyncio.to_thread(_mp3_bytes_to_wav_16k, bytes(buf), dest_path)
                else:
                    dest_path.write_bytes(bytes(buf))
                return True
            except Exception as exc:
                if attempt == retries:
                    print(f"[WARN] Failed '{text}' ({voice}): {exc}")
                    return False
                await asyncio.sleep(1.5 * attempt)
    return False


def _build_organ_pool(manifest_path: str, max_organs: int | None) -> list[str]:
    seen: set[str] = set()
    pool: list[str] = []
    for organ in list(ARABIC_ANATOMY_MAP.keys()) + load_anatomy_keyterms(manifest_path):
        clean = " ".join(str(organ).replace("_", " ").split()).strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            pool.append(clean)
    return pool[:max_organs] if max_organs is not None else pool


async def generate_dataset(
    manifest_path: str,
    output_dir: str,
    max_organs: int | None,
    samples_per_style: int,
    all_templates: bool,
    audio_format: str,
    concurrency: int,
) -> None:
    terms = _build_organ_pool(manifest_path, max_organs)
    out_root = Path(output_dir)
    audio_dir = out_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, str, str, str, Path]] = []
    clip_idx = 0
    for organ_idx, organ in enumerate(terms):
        organ_ar = translate_organ_to_arabic(organ)
        for spec in STYLE_SPECS:
            templates = spec["templates"]
            count = len(templates) if all_templates else max(1, min(samples_per_style, len(templates)))
            for offset in range(count):
                clip_idx += 1
                tmpl = templates[(organ_idx + offset) % len(templates)]
                voice = spec["voices"][(organ_idx + offset) % len(spec["voices"])]
                text = tmpl.format(organ=organ, organ_ar=organ_ar)
                filename = f"clip_{clip_idx:05d}.{audio_format}"
                jobs.append((text, spec["language"], spec["style"], organ, voice, audio_dir / filename))

    print(
        f"Generating {len(jobs)} bilingual/code-switched clips for {len(terms)} anatomical terms "
        f"(format={audio_format}, concurrency={concurrency})..."
    )

    sem = asyncio.Semaphore(max(1, concurrency))
    tasks = [
        _synthesize_clip(sem, text, voice, path, audio_format)
        for text, _, _, _, voice, path in jobs
    ]
    results = await asyncio.gather(*tasks)

    metadata_path = out_root / "metadata.csv"
    written = 0
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "transcription", "language", "style", "organ", "voice"])
        for (text, lang, style, organ, voice, path), ok in zip(jobs, results):
            if ok and path.exists() and path.stat().st_size > 0:
                writer.writerow([f"audio/{path.name}", text, lang, style, organ, voice])
                written += 1

    print(f"Done. Wrote {written}/{len(jobs)} clips and metadata to {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate bilingual English + MSA Arabic + Egyptian code-switched dataset using edge-tts."
    )
    parser.add_argument("--manifest", default="data/manifest.json", help="Path to manifest.json")
    parser.add_argument(
        "--output-dir",
        default="training/medical_dataset",
        help="Output directory for audio/ and metadata.csv",
    )
    parser.add_argument(
        "--max-organs",
        type=int,
        default=None,
        help="Optional cap on number of anatomical structures (default: all)",
    )
    parser.add_argument(
        "--samples-per-style",
        type=int,
        default=2,
        help="Templates per style per organ when --all-templates is not set (default: 2)",
    )
    parser.add_argument(
        "--all-templates",
        action="store_true",
        help="Generate every English, MSA Arabic, and Egyptian code-switched template per organ",
    )
    parser.add_argument(
        "--format",
        choices=["mp3", "wav"],
        default="mp3",
        help="Output audio format (mp3 or 16kHz mono wav)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=6,
        help="Maximum concurrent edge-tts requests",
    )
    args = parser.parse_args()

    asyncio.run(
        generate_dataset(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            max_organs=args.max_organs,
            samples_per_style=args.samples_per_style,
            all_templates=args.all_templates,
            audio_format=args.format,
            concurrency=args.concurrency,
        )
    )


if __name__ == "__main__":
    main()
