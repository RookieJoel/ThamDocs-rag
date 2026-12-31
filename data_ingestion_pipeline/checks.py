"""Decide which pages were parsed badly. Each rule comes from a mistake Docling made on a real page."""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator

from data_ingestion_pipeline.models import Element, PageCheck, ParsedDocument

NUMBER = r"[<>≤≥~]?[+\-−–]?[$€£]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?[%kKMB]?"
VALUE = re.compile(rf"{NUMBER}(?:±{NUMBER})?")  # one value, with or without its error margin
NUMBERED_ROW = re.compile(r"\s*(\d+)\s+[^\W\d_]")  # "1 Post sensitive files"

MIN_GLUED_ROWS = 3
MAX_UNREADABLE_CHARACTERS = 3  # per page; an odd bullet or symbol is harmless


def check_pages(document: ParsedDocument) -> list[PageCheck]:
    """One record per page of the PDF, including pages where nothing was found."""
    by_page: defaultdict[int, list[Element]] = defaultdict(list)
    for element in document.elements:
        by_page[element.page_no].append(element)
    return [PageCheck(page, tuple(page_reasons(by_page[page]))) for page in range(1, document.page_count + 1)]


def page_reasons(elements: list[Element]) -> Iterator[str]:
    if not any(element.content.strip() or element.cells or element.image for element in elements):
        yield "no content"
    for element in elements:
        if packed := packed_cells(element.cells or ()):
            yield f"packed cells: {len(packed)}, such as {shorten(packed[0])}"
        if len(glued := glued_row_numbers(element.cells or ())) >= MIN_GLUED_ROWS:
            yield f"glued row numbers: {len(glued)} rows, such as {shorten(glued[0])}"
    if (unreadable := sum(map(unreadable_characters, elements))) > MAX_UNREADABLE_CHARACTERS:
        yield f"garbled text: {unreadable} unreadable characters"


def packed_cells(cells: tuple[tuple[str, ...], ...]) -> list[str]:
    """Cells that hold several numbers and nothing else: Docling merged neighboring rows or columns."""
    return [cell for row in cells for cell in row if is_packed(cell)]


def is_packed(cell: str) -> bool:
    values = re.sub(r"\s*±\s*", "±", cell).split()
    return len(values) > 1 and all(VALUE.fullmatch(value) for value in values)


def glued_row_numbers(cells: tuple[tuple[str, ...], ...]) -> list[str]:
    """The longest run of "1 Post ...", "2 Install ..." down one column: Docling merged two columns."""
    longest: list[str] = []
    for column in zip(*cells):
        run: list[str] = []
        previous = None
        for cell in column:
            match = NUMBERED_ROW.match(cell)
            number = int(match[1]) if match else None
            if number is None:
                run = []
            elif run and number == previous + 1:
                run = [*run, cell]
            else:
                run = [cell]
            previous = number
            longest = max(longest, run, key=len)
    return longest


def unreadable_characters(element: Element) -> int:
    text = " ".join([element.content, *(cell for row in element.cells or () for cell in row)])
    private_use = sum(unicodedata.category(character) == "Co" for character in text)
    return private_use + text.count("\ufffd") + text.count("(cid:")


def shorten(cell: str, limit: int = 40) -> str:
    return repr(cell if len(cell) <= limit else f"{cell[:limit]}…")
