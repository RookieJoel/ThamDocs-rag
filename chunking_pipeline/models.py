"""The shapes the chunking steps share."""

from dataclasses import dataclass
from enum import StrEnum

from data_ingestion_pipeline.models import ElementKind


class Part(StrEnum):
    MAIN = "main"
    REFERENCES = "references"
    APPENDIX = "appendix"


@dataclass(frozen=True)
class SourceElement:
    """One row of the `ready_elements` view. `content` is the text, or the caption of a table or figure."""

    position: int
    page_no: int
    kind: ElementKind
    section: str
    content: str
    cells: tuple[tuple[str, ...], ...] | None = None
    image_path: str | None = None  # relative to the store folder


@dataclass(frozen=True)
class Chunk:
    """`body` leaves out the title and section path. Whoever embeds the chunk puts them on top."""

    chunk_id: str
    doc_id: str
    settings: str
    kind: ElementKind
    part: Part
    title: str
    section_path: str
    page_start: int
    page_end: int
    first_position: int
    last_position: int
    body: str
    image_path: str | None = None
