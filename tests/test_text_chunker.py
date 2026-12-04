"""Unit tests for markdown stripping, medical pronunciation lexicon, and streaming chunker."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.voice.text_chunker import (
    PronunciationLexicon,
    StreamingSentenceChunker,
    chunk_static_text,
    chunk_token_stream,
    prepare_for_tts,
    strip_markdown,
)

MANIFEST_PATH = Path(
    "/home/antigravity/medverse_sandbox/data/processed/quest3_lod0/final/manifest.json"
)


def test_strip_markdown_removes_formatting_and_preserves_atlas_ids() -> None:
    dirty = (
        "### **MedVerse Summary**\n"
        "- Inspect `rHipp_L` and *gyri* via [Brainnetome](https://atlas.brainnetome.org).\n"
        "> Also review _important_ `FMA_67944` and ```python\nprint('ok')\n```."
    )
    cleaned = strip_markdown(dirty)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "###" not in cleaned
    assert "https://" not in cleaned
    assert "rHipp_L" in cleaned
    assert "FMA_67944" in cleaned
    assert "Brainnetome" in cleaned
    assert "important" in cleaned


def test_pronunciation_lexicon_expands_medical_codes_and_ranges() -> None:
    lexicon = PronunciationLexicon.from_file()
    raw = (
        "Cervical vertebrae C1-C7 and lumbar L4-L5 protect the CNS. "
        "See FMA_67944, BN215, rHipp_L, A4hf_L, CA1, and precentral gyrus gyri."
    )
    spoken = prepare_for_tts(raw, lexicon)
    assert "C 1 through C 7" in spoken
    assert "L 4 through L 5" in spoken
    assert "central nervous system" in spoken
    assert "F.M.A. 67944" in spoken
    assert "Brainnetome region 215" in spoken
    assert "left rostral hippocampus" in spoken
    assert "left head and face primary motor cortex" in spoken
    assert "C.A. 1" in spoken
    assert "pre-central gyrus" in spoken
    assert "jye-rye" in spoken


def test_streaming_chunker_flushes_early_clause_and_avoids_abbreviation_splits() -> None:
    lexicon = PronunciationLexicon.from_file()
    chunker = StreamingSentenceChunker(lexicon=lexicon, min_chars=20, first_clause_min_chars=30)

    tokens = [
        "Dr. ",
        "Smith ",
        "noted ",
        "the ",
        "**hippocampus** ",
        "at ",
        "3.5 ",
        "cm, ",
        "which ",
        "links ",
        "to ",
        "`rHipp_L`. ",
        "Next ",
        "inspect ",
        "`C1-C7` ",
        "vertebrae!",
    ]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(chunker.push(tok))
    emitted.extend(chunker.flush())

    # First clause should flush on comma after >= 30 chars, NOT on "Dr." or "3.5"
    assert len(emitted) == 3
    assert emitted[0] == "Dr. Smith noted the hippocampus at 3.5 cm,"
    assert emitted[1] == "which links to left rostral hippocampus."
    assert emitted[2] == "Next inspect C 1 through C 7 vertebrae!"


@pytest.mark.asyncio
async def test_async_chunk_token_stream_enforces_max_chars_cleanly() -> None:
    lexicon = PronunciationLexicon.from_file()
    words = ["cerebellum"] * 25

    async def _gen() -> AsyncIterator[str]:
        for w in words:
            yield f"{w} "

    chunks = [c async for c in chunk_token_stream(_gen(), lexicon=lexicon, max_chars=90)]
    assert len(chunks) >= 3
    assert all(len(c) <= 95 for c in chunks)
    assert all("cerebellum" in c for c in chunks)


def test_fifteen_real_manifest_brain_and_spine_terms_pronunciation() -> None:
    """Verify 15 real brain & spine entities from quest3_lod0/final/manifest.json."""
    assert MANIFEST_PATH.exists(), f"Missing canonical manifest at {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {item["entity_id"]: item for item in manifest["entities"]}
    lexicon = PronunciationLexicon.from_file()

    # 15 verified real entities spanning Brainnetome brain regions + BodyParts3D spine/brainstem
    selected_cases: list[tuple[str, str, str]] = [
        ("brainnetome:215", "rHipp_L", "left rostral hippocampus"),
        ("brainnetome:216", "rHipp_R", "right rostral hippocampus"),
        ("brainnetome:217", "cHipp_L", "left caudal hippocampus"),
        ("brainnetome:218", "cHipp_R", "right caudal hippocampus"),
        ("brainnetome:053", "A4hf_L", "left head and face primary motor cortex"),
        ("brainnetome:057", "A4ul_L", "left upper limb primary motor cortex"),
        ("brainnetome:211", "mAmyg_L", "left medial amygdala"),
        ("brainnetome:214", "lAmyg_R", "right lateral amygdala"),
        ("brainnetome:231", "mPFtha_L", "left prefrontal thalamus"),
        ("bodyparts3d:FJ1781", "FMA67944 cerebellum", "F.M.A. 67944 cerebellum"),
        ("bodyparts3d:FJ1775", "pons", "pons"),
        ("bodyparts3d:FJ1769", "medulla_oblongata", "medulla oblongata"),
        ("bodyparts3d:FJ1742", "corpus_callosum", "corpus callosum"),
        ("bodyparts3d:FJ3176", "C1 atlas and C2 axis", "C 1 atlas and C 2 axis"),
        ("bodyparts3d:FJ3165", "L4-L5 and spinal_cord", "L 4 through L 5 and spinal cord"),
    ]

    assert len(selected_cases) == 15
    for entity_id, prompt_fragment, expected_substring in selected_cases:
        assert entity_id in by_id, f"Entity {entity_id} missing from real manifest.json"
        chunks = chunk_static_text(f"**Anatomy:** Inspect `{prompt_fragment}`.", lexicon=lexicon)
        combined = " ".join(chunks)
        assert expected_substring in combined, (
            f"For {entity_id}: expected {expected_substring!r} in {combined!r}"
        )
        assert "`" not in combined
        assert "**" not in combined
        assert "_" not in combined
