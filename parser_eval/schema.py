"""File formats: what a human labels, and what a parser must output."""

from enum import StrEnum
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

PLACEHOLDER = "TODO"


class Category(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    SCAN = "scan"


class StrictModel(BaseModel):
    # Forbid unknown keys so a typo in a hand-written label fails loudly.
    model_config = ConfigDict(extra="forbid", frozen=True)


class Table(StrictModel):
    """Rows of cells, header included. Repeat a merged cell's value in every cell it spans."""

    cells: list[list[str]]
    caption: str = ""


class FigureLabel(StrictModel):
    caption: str = ""
    # Each fact is a list of accepted wordings; any one of them counts.
    key_facts: list[list[str]] = Field(min_length=1)


class PageLabel(StrictModel):
    page_id: str
    source_file: str
    page: int = Field(ge=1)
    category: Category
    # Only verified labels are scored. Set to true after checking against the page image.
    verified: bool = False
    # True when the pipeline's page checks should reject this page.
    should_flag: bool = False
    # Short unique snippets, listed in the order a person reads them.
    reading_order: list[str] = []
    tables: list[Table] = []
    figures: list[FigureLabel] = []

    @model_validator(mode="after")
    def verified_label_has_content(self) -> "PageLabel":
        if not self.verified:
            return self
        if any(value.startswith(PLACEHOLDER) for value in self._labeled_strings()):
            raise ValueError(f"replace or remove every {PLACEHOLDER} before setting verified to true")
        if any(not snippet.strip() for snippet in self.reading_order):
            raise ValueError("reading_order contains an empty snippet")
        if any(not cell_count(table) for table in self.tables):
            raise ValueError("a labeled table has no non-empty cells")
        if any(not w.strip() for f in self.figures for fact in f.key_facts for w in fact):
            raise ValueError("key_facts contains an empty wording")
        if any(not fact for f in self.figures for fact in f.key_facts):
            raise ValueError("key_facts contains a fact with no wordings")
        if not (self.reading_order or self.tables or self.figures or self.should_flag):
            raise ValueError("a verified label needs something to score")
        return self

    def _labeled_strings(self) -> list[str]:
        cells = [cell for table in self.tables for row in table.cells for cell in row]
        wordings = [w for figure in self.figures for fact in figure.key_facts for w in fact]
        return [*self.reading_order, *cells, *wordings]


class PagePrediction(StrictModel):
    page_id: str
    text: str = ""
    tables: list[Table] = []
    figure_descriptions: list[str] = []
    flagged: bool = False
    seconds: float | None = Field(default=None, ge=0)


def cell_count(table: Table) -> int:
    return sum(bool(cell.strip()) for row in table.cells for cell in row)


Page = TypeVar("Page", PageLabel, PagePrediction)


def load_pages(folder: Path, model: type[Page]) -> dict[str, Page]:
    """Load every JSON file in a folder, keyed by page_id."""
    pages: dict[str, Page] = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("._"):  # macOS metadata files on exFAT drives
            continue
        try:
            page = model.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if page.page_id != path.stem:
            raise ValueError(f"{path}: page_id {page.page_id!r} must match the file name")
        pages[page.page_id] = page
    return pages
