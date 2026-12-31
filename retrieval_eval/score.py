"""Decide whether a chunk holds the answer, and score rankings against the test questions."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from search_pipeline.rank import SearchableChunk

TOP = 5


@dataclass(frozen=True)
class Source:
    source_file: str
    page: int
    kind: str
    marker: str  # a quote from the text, or how the caption of the table or figure starts


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    sources: list[Source]


def load_questions(path: Path) -> list[Question]:
    data = json.loads(path.read_text())
    return [
        Question(
            item["id"],
            item["type"],
            item["question"],
            [Source(s["source_file"], s["page"], s["kind"], s.get("quote") or s["caption"]) for s in item["found_in"]],
        )
        for item in (data["questions"] if isinstance(data, dict) else data)
    ]


def is_answer(chunk: SearchableChunk, source: Source) -> bool:
    if (chunk.source_file, chunk.kind) != (source.source_file, source.kind):
        return False
    if not chunk.page_start <= source.page <= chunk.page_end:
        return False
    body, marker = " ".join(chunk.body.split()), " ".join(source.marker.split())
    if source.kind == "text":
        return marker in body
    return re.match(re.escape(marker) + r"(?!\d)", body) is not None


def first_hit(ranked: list[SearchableChunk], sources: list[Source]) -> int | None:
    """The rank, from 1, of the first chunk that holds any listed source."""
    hits = (rank for rank, chunk in enumerate(ranked, start=1) if any(is_answer(chunk, s) for s in sources))
    return next(hits, None)


def sources_found(ranked: list[SearchableChunk], sources: list[Source]) -> float:
    return sum(any(is_answer(chunk, source) for chunk in ranked) for source in sources) / len(sources)


def summarize(ranks: list[int | None]) -> tuple[int, float]:
    """How many questions had an answer in the top 5, and the mean of 1 / rank (MRR)."""
    return sum(rank is not None and rank <= TOP for rank in ranks), sum(1 / rank for rank in ranks if rank) / len(ranks)
