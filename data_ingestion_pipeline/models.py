"""The shapes every step shares. They know nothing about Docling or SQLite."""

from dataclasses import dataclass
from enum import StrEnum


class ElementKind(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"


class PageStatus(StrEnum):
    OK = "ok"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class Element:
    """One paragraph, table or figure. `content` is its text, or the caption of a table or figure."""

    position: int  # place in the reading order of the whole document
    page_no: int
    kind: ElementKind
    section: str
    content: str
    cells: tuple[tuple[str, ...], ...] | None = None
    image: bytes | None = None  # PNG


@dataclass(frozen=True)
class ParsedDocument:
    page_count: int
    elements: tuple[Element, ...]


@dataclass(frozen=True)
class PageCheck:
    page_no: int
    reasons: tuple[str, ...] = ()

    @property
    def status(self) -> PageStatus:
        return PageStatus.QUARANTINED if self.reasons else PageStatus.OK
