"""Realistic simulated Anatomy RAG streams using real canonical MedVerse manifest.json IDs.

This module exercises the full real-time voice pipeline (async LLM token streaming ->
markdown stripping -> medical pronunciation lexicon -> sentence chunking -> streaming TTS)
before Issue #2's live vector-DB RAG endpoint (``/api/v1/tutor/ask``) is merged.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from app.voice.protocol import MockRagTopic


@dataclass(frozen=True)
class MockRagScenario:
    """A realistic Anatomy Tutor explanation paired with real manifest.json entity IDs."""

    topic: MockRagTopic
    title: str
    highlight_entity_ids: list[str]
    markdown_response: str


# Entity IDs verified directly against MedVerseAI quest3_lod0/final/manifest.json:
# - Hippocampus: brainnetome:215..218 (rHipp_L, rHipp_R, cHipp_L, cHipp_R)
# - Precentral gyrus: brainnetome:053..058 (A4hf_L/R, A6cdl_L/R, A4ul_L/R)
# - Cerebellum: bodyparts3d:FJ1781 (cerebellum L), bodyparts3d:FJ1830 (cerebellum R)
# - Spine: bodyparts3d:FJ3176 (C1 atlas), FJ3177 (C2 axis), FJ3161 (C3),
#          FJ3165 (L4), FJ3168 (L5), FJ1737 (spinal cord)
MOCK_RAG_SCENARIOS: dict[MockRagTopic, MockRagScenario] = {
    "hippocampus": MockRagScenario(
        topic="hippocampus",
        title="Hippocampus (Medial Temporal Lobe)",
        highlight_entity_ids=[
            "brainnetome:215",
            "brainnetome:216",
            "brainnetome:217",
            "brainnetome:218",
        ],
        markdown_response=(
            "The **hippocampus** is a seahorse-shaped structure located deep within the "
            "medial temporal lobe, highlighted now across both hemispheres "
            "(`rHipp_L` and `rHipp_R`). "
            "It plays a central role in consolidating short-term experiences into long-term "
            "declarative memory and spatial navigation via the `CA1` and `CA3` subfields. "
            "Clinically, bilateral hippocampal atrophy is one of the earliest structural markers "
            "observed on `MRI` in Alzheimer's disease."
        ),
    ),
    "precentral_gyrus": MockRagScenario(
        topic="precentral_gyrus",
        title="Precentral Gyrus (Primary Motor Cortex / M1)",
        highlight_entity_ids=[
            "brainnetome:053",
            "brainnetome:054",
            "brainnetome:057",
            "brainnetome:058",
        ],
        markdown_response=(
            "The **precentral gyrus**, also known as primary motor cortex or `M1`, runs "
            "immediately anterior to the central sulcus in the frontal lobe. "
            "Neurons along this cortical strip are organized somatotopically into the motor "
            "homunculus, controlling voluntary contralateral movement from the head and face "
            "(`A4hf_L`) up to the upper limb (`A4ul_L`) and trunk. "
            "Damage to these gyri produces contralateral upper motor neuron weakness."
        ),
    ),
    "cerebellum": MockRagScenario(
        topic="cerebellum",
        title="Cerebellum (Posterior Cranial Fossa — FMA67944)",
        highlight_entity_ids=[
            "bodyparts3d:FJ1781",
            "bodyparts3d:FJ1830",
        ],
        markdown_response=(
            "The **cerebellum** (`FMA67944`) sits beneath the occipital lobes in the posterior "
            "cranial fossa, directly dorsal to the pons and medulla oblongata. "
            "Rather than initiating movement itself, it continuously compares motor commands "
            "with proprioceptive feedback to fine-tune posture, balance, and smooth coordination. "
            "Unilateral cerebellar lesions typically cause ipsilateral ataxia and intention tremor."
        ),
    ),
    "spine": MockRagScenario(
        topic="spine",
        title="Vertebral Column & Spinal Cord (C1-C7, L4-L5)",
        highlight_entity_ids=[
            "bodyparts3d:FJ3176",
            "bodyparts3d:FJ3177",
            "bodyparts3d:FJ3161",
            "bodyparts3d:FJ3165",
            "bodyparts3d:FJ3168",
            "bodyparts3d:FJ1737",
        ],
        markdown_response=(
            "The **vertebral column** protects the spinal cord across distinct anatomical regions, "
            "starting at the cervical vertebrae `C1-C7`, where the atlas (`C1`) and axis (`C2`) "
            "support skull rotation. "
            "Moving inferiorly to the lumbar spine, the `L4-L5` intervertebral segment carries "
            "substantial axial load and is the most frequent site of disc herniation and sciatica."
        ),
    ),
}

_TOKEN_SPLIT_RE = re.compile(r"\S+\s*")


def get_mock_rag_scenario(topic: MockRagTopic) -> MockRagScenario:
    """Return the predefined mock RAG scenario for ``topic``."""
    return MOCK_RAG_SCENARIOS[topic]


async def stream_mock_rag_tokens(
    topic: MockRagTopic,
    *,
    token_delay_ms: int = 18,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[str]:
    """Yield realistic word-level LLM tokens asynchronously with configurable pacing."""
    scenario = get_mock_rag_scenario(topic)
    tokens = _TOKEN_SPLIT_RE.findall(scenario.markdown_response)
    delay_s = max(0.0, token_delay_ms / 1000.0)

    for token in tokens:
        if cancel_event is not None and cancel_event.is_set():
            return
        yield token
        if delay_s > 0:
            if cancel_event is not None:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay_s)
                    return
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(delay_s)


class ManifestEntityIndex:
    """Lightweight read-only index over MedVerse's canonical ``manifest.json`` (if present)."""

    def __init__(self, entities_by_id: dict[str, dict[str, object]]) -> None:
        self._entities = entities_by_id

    @classmethod
    def from_file(cls, path: Path | str) -> ManifestEntityIndex:
        p = Path(path)
        if not p.exists():
            return cls({})
        data = json.loads(p.read_text(encoding="utf-8"))
        entities = data.get("entities", [])
        out: dict[str, dict[str, object]] = {}
        for item in entities:
            eid = item.get("entity_id") or item.get("id")
            if eid:
                out[str(eid)] = item
        return cls(out)

    def __len__(self) -> int:
        return len(self._entities)

    def resolve_highlight_ids(self, selected_entity_id: str | None) -> list[str]:
        """Return canonical highlight IDs for a client-provided selection or FMA/atlas ID."""
        if not selected_entity_id:
            return []
        cleaned = selected_entity_id.strip()
        if not cleaned:
            return []
        if cleaned in self._entities:
            return [cleaned]
        # Allow matching by ontology_ids (e.g., FMA67944 or FMA_67944 -> FMA67944)
        normalized_fma = cleaned.replace("_", "").upper()
        matches: list[str] = []
        for eid, info in self._entities.items():
            raw_oids = info.get("ontology_ids", [])
            if isinstance(raw_oids, list) and any(
                str(oid).replace("_", "").upper() == normalized_fma for oid in raw_oids
            ):
                matches.append(eid)
        return matches if matches else [cleaned]
