"""Turn one document's elements into chunks: text by section, each table whole, each figure with its caption."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from itertools import groupby

from chunking_pipeline.models import Chunk, SourceElement
from chunking_pipeline.sections import Labelled, join_broken, label_sections
from chunking_pipeline.split import Splitter
from data_ingestion_pipeline.models import ElementKind

MIN_FIGURE_SIDE_PX = 100  # images are stored at 2x, so this is 50 pt
FIGURE_CAPTION = re.compile(r"Fig(ure|\.) ?S?\d+ ?[:|.]")
CAPTION_SEARCH = range(-3, 6)  # positions around a figure where a loose caption may be

ImageSize = Callable[[str], tuple[int, int]]


def chunk_document(
    doc_id: str, elements: list[SourceElement], split: Splitter, settings: str, image_size: ImageSize
) -> list[Chunk]:
    title = next((element.section for element in elements if element.section), "")
    kept = [e for e in elements if e.kind != ElementKind.FIGURE or _is_real_figure(e, image_size)]
    captions = _loose_captions(kept)
    moved = {caption.position for caption in captions.values()}
    known_positions = {element.position for element in elements}
    labelled = label_sections(elements)
    kept_positions = {element.position for element in kept}

    def make(kind: ElementKind, label: Labelled, body: str, sources: list[SourceElement]) -> Chunk:
        return Chunk(
            chunk_id="",
            doc_id=doc_id,
            settings=settings,
            kind=kind,
            part=label.part,
            title=title,
            section_path=label.path,
            page_start=min(e.page_no for e in sources),
            page_end=max(e.page_no for e in sources),
            first_position=min(e.position for e in sources),
            last_position=max(e.position for e in sources),
            body=body,
            image_path=sources[0].image_path,
        )

    chunks = []
    texts = [x for x in labelled if x.element.kind == ElementKind.TEXT and x.element.position not in moved]
    for _, group in groupby(texts, key=lambda x: (x.path, x.part)):
        section = list(group)
        label = section[0]
        written = [x.element for x in section if x.element.content.strip() and x.element.content != x.element.section]
        text = ""
        starts: list[tuple[int, SourceElement]] = []
        for paragraph in join_broken(written, label.part, known_positions):
            text += "\n\n" if text else ""
            starts += [(len(text) + start, element) for start, element in paragraph.starts]
            text += paragraph.text
        for start, end in split(text):
            sources = [e for at, e in starts if at < end and at + len(e.content) > start]
            chunks.append(make(ElementKind.TEXT, label, text[start:end], sources))

    for label in labelled:
        element = label.element
        if element.kind == ElementKind.TABLE:
            body = "\n\n".join(part for part in (element.content.strip(), _grid(element.cells or ())) if part)
            chunks.append(make(ElementKind.TABLE, label, body, [element]))
        elif element.kind == ElementKind.FIGURE and element.position in kept_positions:
            caption = captions.get(element.position)
            sources = [element, caption] if caption else [element]
            body = (caption or element).content.strip()
            chunks.append(make(ElementKind.FIGURE, label, body, sources))
    return _with_ids(chunks)


def _is_real_figure(element: SourceElement, image_size: ImageSize) -> bool:
    """A caption is proof enough. Without one, small images are icons and logos."""
    if element.content.strip():
        return True
    return element.image_path is not None and min(image_size(element.image_path)) >= MIN_FIGURE_SIDE_PX


def _loose_captions(elements: list[SourceElement]) -> dict[int, SourceElement]:
    """Captions the parser left as plain text, by figure position. A figure with several candidates gets none."""
    by_position = {element.position: element for element in elements}
    found = {}
    for figure in elements:
        if figure.kind != ElementKind.FIGURE or figure.content.strip():
            continue
        nearby = [by_position.get(figure.position + offset) for offset in CAPTION_SEARCH]
        candidates = [
            e
            for e in nearby
            if e
            and e.kind == ElementKind.TEXT
            and e.page_no == figure.page_no
            and FIGURE_CAPTION.match(e.content)
        ]
        if len(candidates) == 1:
            found[figure.position] = candidates[0]
    claims = Counter(caption.position for caption in found.values())
    return {position: caption for position, caption in found.items() if claims[caption.position] == 1}


def _grid(cells: tuple[tuple[str, ...], ...]) -> str:
    rows = ["| " + " | ".join(" ".join(cell.split()).replace("|", "\\|") for cell in row) + " |" for row in cells]
    if rows:
        rows.insert(1, "|" + " --- |" * len(cells[0]))
    return "\n".join(rows)


def _with_ids(chunks: list[Chunk]) -> list[Chunk]:
    """IDs come from content, not position, so an unchanged chunk keeps its embedding. Exact repeats get a number."""
    seen: Counter[tuple[str, ...]] = Counter()
    result = []
    for chunk in chunks:
        content = (chunk.doc_id, chunk.settings, chunk.kind, chunk.title, chunk.section_path, chunk.body, chunk.image_path or "")
        key = json.dumps([*content, seen[content]], ensure_ascii=False)
        seen[content] += 1
        result.append(replace(chunk, chunk_id=hashlib.sha256(key.encode()).hexdigest()[:32]))
    return result
