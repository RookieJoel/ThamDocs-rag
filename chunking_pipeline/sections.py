"""Work out where each element sits in its paper, and mend paragraphs that the page layout broke in two."""

import re
from collections.abc import Collection
from dataclasses import dataclass

from chunking_pipeline.models import Part, SourceElement
from chunking_pipeline.split import word_count

NUMBERED = re.compile(r"((?:[A-Z]|\d+)(?:\.\d+)*)\.?\s+\S")  # "3 Results", "H.4.1. Workspace 11"
REFERENCES = re.compile(r"\s*(references|bibliography)\s*", re.IGNORECASE)
ENDS_LIKE_A_SENTENCE = re.compile(r"[.!?:;)\]\"”]\s*$")
STARTS_MID_SENTENCE = re.compile(r"[a-z0-9]")
CAPTION = re.compile(r"Fig|Table")
MIN_WORDS_TO_JOIN = 8  # shorter pieces are mostly code, chart labels and author names


@dataclass(frozen=True)
class Labelled:
    element: SourceElement
    path: str
    part: Part


@dataclass(frozen=True)
class Paragraph:
    text: str
    starts: tuple[tuple[int, SourceElement], ...]  # where each element begins in the text


def label_sections(elements: list[SourceElement]) -> list[Labelled]:
    """Parents come from section numbers. An unnumbered heading goes under the last numbered one."""
    numbered: dict[tuple[str, ...], str] = {}
    last_numbered = path = ""
    part = Part.MAIN
    previous = None
    labelled = []
    for element in elements:
        section = element.section
        if section != previous:
            previous = section
            match = NUMBERED.match(section)
            if REFERENCES.fullmatch(section):
                part, path = Part.REFERENCES, section
            else:
                if part is Part.REFERENCES:
                    part = Part.APPENDIX
                if match:
                    number = tuple(match[1].split("."))
                    numbered[number] = section
                    parents = (number[:depth] for depth in range(1, len(number) + 1))
                    path = last_numbered = " > ".join(numbered[key] for key in parents if key in numbered)
                else:
                    path = f"{last_numbered} > {section}" if last_numbered else section
        labelled.append(Labelled(element, path, part))
    return labelled


def join_broken(elements: list[SourceElement], part: Part, known_positions: Collection[int]) -> list[Paragraph]:
    """Rejoin paragraphs that a page or column break cut mid-sentence.

    A position missing from `known_positions` was on a quarantined page, so the text around it doesn't connect.
    """
    paragraphs: list[Paragraph] = []
    for element in elements:
        if paragraphs and _continues(paragraphs[-1], element, part, known_positions):
            before = paragraphs[-1]
            start = len(before.text) + 1
            paragraphs[-1] = Paragraph(f"{before.text} {element.content}", (*before.starts, (start, element)))
        else:
            paragraphs.append(Paragraph(element.content, ((0, element),)))
    return paragraphs


def _continues(before: Paragraph, element: SourceElement, part: Part, known_positions: Collection[int]) -> bool:
    between = range(before.starts[-1][1].position + 1, element.position)
    return (
        part is not Part.APPENDIX
        and all(position in known_positions for position in between)
        and not CAPTION.match(before.text)
        and not ENDS_LIKE_A_SENTENCE.search(before.text)
        and STARTS_MID_SENTENCE.match(element.content) is not None
        and min(word_count(before.text), word_count(element.content)) >= MIN_WORDS_TO_JOIN
    )
