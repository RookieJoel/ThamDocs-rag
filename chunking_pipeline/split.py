"""Cut one section's text into chunks: LangChain picks the cuts, and we repeat whole sentences across them.

LangChain's own overlap only repeats whole pieces, usually paragraphs. Most are too long to fit, so it would often
repeat nothing.

A splitter returns (start, end) spans instead of strings, so each chunk can be traced back to its pages.
Sizes are in words, separated by whitespace.
"""

import re
from collections.abc import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

Span = tuple[int, int]
Splitter = Callable[[str], list[Span]]

PARAGRAPH = r"\n\n+"
SENTENCE = r"(?<=[.!?])\s+(?=[A-Z0-9\"“])"
WORD = r"\s+"


def word_count(text: str) -> int:
    return len(text.split())


def make_splitter(max_words: int, overlap_words: int) -> Splitter:
    if not 0 <= overlap_words < max_words:
        raise ValueError("the overlap must be at least 0 and smaller than the chunk size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_words - overlap_words,  # leaves room for the repeated sentences
        chunk_overlap=0,
        length_function=word_count,
        separators=[PARAGRAPH, SENTENCE, WORD],
        is_separator_regex=True,
    )

    def split(text: str) -> list[Span]:
        pieces = [text] if word_count(text) <= max_words else splitter.split_text(text)
        sentence_starts = [match.end() for match in re.finditer(rf"{PARAGRAPH}\s*|{SENTENCE}", text)]
        spans: list[Span] = []
        end = 0
        for piece in filter(None, map(str.strip, pieces)):
            cut = text.index(piece, end)  # only whitespace lies between pieces, so this is the exact place
            start = cut
            if spans:
                repeated = (s for s in sentence_starts if spans[-1][0] < s < cut)
                start = next((s for s in repeated if word_count(text[s:cut]) <= overlap_words), cut)
            end = cut + len(piece)
            spans.append((start, end))
        return spans

    return split
