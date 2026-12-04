"""Markdown sanitization, medical pronunciation lexicon, and streaming clause/sentence chunker.

Designed for low-latency LLM/RAG token streams: splits raw streamed tokens at
natural sentence or first-clause boundaries first, then strips markdown syntax
and applies the MedVerse medical pronunciation lexicon before TTS synthesis.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LEXICON_PATH = Path(__file__).with_name("pronunciation_lexicon.json")

# Common abbreviations that end in a period but should NOT terminate a spoken sentence.
_NON_BREAKING_ABBREVS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "fig",
        "no",
        "vs",
        "approx",
        "e.g",
        "i.e",
        "etc",
        "st",
        "al",
    }
)

_RE_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\n?(.*?)```", re.DOTALL)
_RE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_RE_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_RE_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_RE_BLOCKQUOTE = re.compile(r"(?m)^\s*>\s?")
_RE_HRULE = re.compile(r"(?m)^\s*(?:[-*_]\s*){3,}$")
_RE_BULLET = re.compile(r"(?m)^\s*[-*+]\s+")
_RE_INLINE_CODE = re.compile(r"`([^`]+)`")
_RE_BOLD_STAR = re.compile(r"\*\*([^*]+?)\*\*")
_RE_ITALIC_STAR = re.compile(r"(?<!\*)\*([^*]+?)\*(?!\*)")
_RE_STRIKE = re.compile(r"~~([^~]+?)~~")
# Underscore emphasis only at non-word boundaries so identifiers like rHipp_L and FMA_67944 survive!
_RE_BOLD_UNDER = re.compile(r"(?<!\w)__([^_]+?)__(?!\w)")
_RE_ITALIC_UNDER = re.compile(r"(?<!\w)_([^_]+?)_(?!\w)")
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_MULTI_SPACE = re.compile(r"[ \t]+")
_RE_MULTI_NEWLINE = re.compile(r"\n{2,}")


def strip_markdown(text: str) -> str:
    """Remove Markdown formatting while preserving readable medical terms and atlas identifiers."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _RE_CODE_FENCE.sub(lambda m: f" {m.group(1).strip()} ", cleaned)
    cleaned = _RE_IMAGE.sub(r"\1", cleaned)
    cleaned = _RE_LINK.sub(r"\1", cleaned)
    cleaned = _RE_HRULE.sub(" ", cleaned)
    cleaned = _RE_HEADING.sub("", cleaned)
    cleaned = _RE_BLOCKQUOTE.sub("", cleaned)
    cleaned = _RE_BULLET.sub("", cleaned)
    cleaned = _RE_INLINE_CODE.sub(r"\1", cleaned)
    cleaned = _RE_BOLD_STAR.sub(r"\1", cleaned)
    cleaned = _RE_ITALIC_STAR.sub(r"\1", cleaned)
    cleaned = _RE_STRIKE.sub(r"\1", cleaned)
    cleaned = _RE_BOLD_UNDER.sub(r"\1", cleaned)
    cleaned = _RE_ITALIC_UNDER.sub(r"\1", cleaned)
    cleaned = _RE_HTML_TAG.sub(" ", cleaned)
    # Remove any leftover stray markdown emphasis tokens
    cleaned = cleaned.replace("**", "").replace("`", "")
    # Turn line breaks into sentence spacing if a line didn't end with punctuation
    lines = [line.strip() for line in _RE_MULTI_NEWLINE.sub("\n", cleaned).split("\n")]
    joined_parts: list[str] = []
    for line in lines:
        if not line:
            continue
        if joined_parts and joined_parts[-1][-1] not in ".?!;:,":
            joined_parts[-1] = f"{joined_parts[-1]}."
        joined_parts.append(line)

    result = " ".join(joined_parts)
    result = _RE_MULTI_SPACE.sub(" ", result).strip()
    return result


@dataclass(frozen=True)
class _CompiledRule:
    name: str
    regex: re.Pattern[str]
    replacement: str


class PronunciationLexicon:
    """Editable regex + exact-term pronunciation preprocessor for medical/anatomy speech."""

    def __init__(
        self,
        exact_terms: dict[str, str],
        patterns: list[dict[str, str]],
    ) -> None:
        self.exact_terms = dict(exact_terms)
        self._pattern_rules: list[_CompiledRule] = [
            _CompiledRule(
                name=entry.get("name", f"pattern_{idx}"),
                regex=re.compile(entry["pattern"]),
                replacement=entry["replacement"],
            )
            for idx, entry in enumerate(patterns)
        ]

        # Sort exact terms longest-first so multi-word phrases win over substrings.
        sorted_terms = sorted(exact_terms.items(), key=lambda kv: len(kv[0]), reverse=True)
        self._exact_rules: list[_CompiledRule] = []
        for term, replacement in sorted_terms:
            # Acronyms containing uppercase letters or underscores (e.g. rHipp_L, FMA, CA1)
            # are matched case-sensitively if mixed/all-caps short code, else case-insensitively.
            is_code = ("_" in term) or (term.isupper() and len(term) <= 5) or any(
                c.isdigit() for c in term
            )
            flags = 0 if is_code else re.IGNORECASE
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
                flags,
            )
            self._exact_rules.append(
                _CompiledRule(name=term, regex=pattern, replacement=replacement)
            )

    @classmethod
    def from_file(cls, path: Path | str = DEFAULT_LEXICON_PATH) -> PronunciationLexicon:
        """Load pronunciation rules from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            exact_terms=raw.get("exact_terms", {}),
            patterns=raw.get("patterns", []),
        )

    def apply(self, text: str) -> str:
        """Apply regex patterns (vertebral ranges, FMA/BN IDs) then exact anatomical terms."""
        if not text:
            return ""
        out = text
        for rule in self._pattern_rules:
            out = rule.regex.sub(rule.replacement, out)
        for rule in self._exact_rules:
            out = rule.regex.sub(rule.replacement, out)
        return _RE_MULTI_SPACE.sub(" ", out).strip()


def prepare_for_tts(text: str, lexicon: PronunciationLexicon | None = None) -> str:
    """Clean markdown formatting and apply pronunciation overrides for speech synthesis."""
    cleaned = strip_markdown(text)
    if not cleaned:
        return ""
    if lexicon is not None:
        cleaned = lexicon.apply(cleaned)
    return cleaned


def _is_false_sentence_break(text: str, punct_idx: int) -> bool:
    """Return True if a period at ``punct_idx`` is a decimal point or common abbreviation."""
    ch = text[punct_idx]
    if ch != ".":
        return False

    # Decimal number like 3.5 or 0.65
    if (
        punct_idx > 0
        and punct_idx + 1 < len(text)
        and text[punct_idx - 1].isdigit()
        and text[punct_idx + 1].isdigit()
    ):
        return True

    # Preceding word token
    start = punct_idx - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    token = text[start + 1 : punct_idx].lower()
    if token in _NON_BREAKING_ABBREVS:
        return True
    # Single-letter initial like "A." or "F.M.A."
    if len(token) == 1 and token.isalpha():
        return True
    return False


class StreamingSentenceChunker:
    """Incremental text buffer that flushes natural spoken clauses/sentences for low TTFA.

    Strategy:
      - Accumulates incoming tokens without splitting mid-word.
      - Flushes on hard boundaries (``.``, ``?``, ``!``, ``;``, ``\\n``) once at least
        ``min_chars`` have accumulated.
      - For the very first chunk only, may also flush on a soft clause break (``,`` or ``:``)
        once ``first_clause_min_chars`` have accumulated so the user hears speech sooner.
      - Enforces a safety ``max_chars`` cap by breaking at the last whitespace boundary.
    """

    def __init__(
        self,
        lexicon: PronunciationLexicon | None = None,
        *,
        min_chars: int = 20,
        first_clause_min_chars: int = 22,
        first_chunk_max_chars: int = 65,
        max_chars: int = 180,
    ) -> None:
        self.lexicon = lexicon
        self.min_chars = min_chars
        self.first_clause_min_chars = first_clause_min_chars
        self.first_chunk_max_chars = first_chunk_max_chars
        self.max_chars = max_chars
        self._buffer = ""
        self._emitted_count = 0

    def push(self, token: str) -> list[str]:
        """Append a streamed token and return zero or more ready-to-speak cleaned chunks."""
        if not token:
            return []
        self._buffer += token
        return self._drain(final=False)

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at the end of a stream."""
        return self._drain(final=True)

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        n = len(buf)
        if n == 0:
            return None

        # 1. Hard sentence / clause endings: . ? ! ; or newline
        for idx, ch in enumerate(buf):
            if ch == "\n" and idx >= self.min_chars:
                return idx + 1
            if ch in ".?!;":
                # Require trailing whitespace after terminal punctuation
                next_idx = idx + 1
                while next_idx < n and buf[next_idx] in "\"')]*`":
                    next_idx += 1
                has_boundary_after = next_idx < n and buf[next_idx].isspace()
                if not has_boundary_after:
                    continue
                if _is_false_sentence_break(buf, idx):
                    continue
                if next_idx >= self.min_chars:
                    return next_idx

        # 2. Fast first-clause flush on comma/colon or short ceiling so TTFA stays low
        if self._emitted_count == 0 and n >= self.first_clause_min_chars:
            for idx, ch in enumerate(buf):
                if ch in ",:" and idx >= self.first_clause_min_chars:
                    next_idx = idx + 1
                    if next_idx < n and buf[next_idx].isspace():
                        return next_idx
            if n >= self.first_chunk_max_chars:
                ws = buf.rfind(" ", self.first_clause_min_chars, self.first_chunk_max_chars)
                if ws != -1:
                    return ws + 1

        # 3. Hard ceiling to avoid unbounded buffering on run-on text without punctuation
        if n >= self.max_chars:
            ws = buf.rfind(" ", self.min_chars, self.max_chars)
            if ws != -1:
                return ws + 1
            return self.max_chars

        return None

    def _drain(self, *, final: bool) -> list[str]:
        chunks: list[str] = []
        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            raw_piece = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:].lstrip(" \t")
            spoken = prepare_for_tts(raw_piece, self.lexicon)
            if spoken:
                self._emitted_count += 1
                chunks.append(spoken)

        if final and self._buffer.strip():
            spoken = prepare_for_tts(self._buffer, self.lexicon)
            self._buffer = ""
            if spoken:
                self._emitted_count += 1
                chunks.append(spoken)
        elif final:
            self._buffer = ""

        return chunks


def chunk_static_text(
    text: str,
    lexicon: PronunciationLexicon | None = None,
    *,
    min_chars: int = 20,
    first_clause_min_chars: int = 22,
    first_chunk_max_chars: int = 65,
    max_chars: int = 180,
) -> list[str]:
    """Split a complete static text string into ordered, TTS-ready spoken clauses/sentences."""
    chunker = StreamingSentenceChunker(
        lexicon=lexicon,
        min_chars=min_chars,
        first_clause_min_chars=first_clause_min_chars,
        first_chunk_max_chars=first_chunk_max_chars,
        max_chars=max_chars,
    )
    out = chunker.push(text)
    out.extend(chunker.flush())
    return out


async def chunk_token_stream(
    tokens: AsyncIterator[str],
    lexicon: PronunciationLexicon | None = None,
    *,
    min_chars: int = 20,
    first_clause_min_chars: int = 22,
    first_chunk_max_chars: int = 65,
    max_chars: int = 180,
) -> AsyncIterator[str]:
    """Consume an async LLM/RAG token stream and yield TTS-ready spoken clauses/sentences."""
    chunker = StreamingSentenceChunker(
        lexicon=lexicon,
        min_chars=min_chars,
        first_clause_min_chars=first_clause_min_chars,
        first_chunk_max_chars=first_chunk_max_chars,
        max_chars=max_chars,
    )
    async for token in tokens:
        for chunk in chunker.push(token):
            yield chunk
    for chunk in chunker.flush():
        yield chunk


def iter_static_chunks(
    tokens: Iterable[str],
    lexicon: PronunciationLexicon | None = None,
) -> list[str]:
    """Synchronous convenience helper for testing token sequences."""
    chunker = StreamingSentenceChunker(lexicon=lexicon)
    out: list[str] = []
    for tok in tokens:
        out.extend(chunker.push(tok))
    out.extend(chunker.flush())
    return out
