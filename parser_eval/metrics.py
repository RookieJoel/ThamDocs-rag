"""Pure scoring functions. No file access, no parser-specific code."""

import re
import unicodedata
from dataclasses import dataclass

from parser_eval.schema import FigureLabel, Table, cell_count

# Curly quotes, minus sign, Unicode hyphens, and en dash become their keyboard equivalents.
# The increment sign becomes the Greek delta (lowercase, because text is case-folded first).
LOOKALIKES = str.maketrans("‘’“”\u2212\u2010\u2011\u2013\u2206", "''\"\"----\u03b4")

# A space matters only between two letters or two digits: "55.6 ± 2.7" equals "55.6±2.7".
OPTIONAL_SPACE = re.compile(r"(?<=\d) (?!\d)|(?<=[^\W\d_]) (?![^\W\d_])|(?<=[\W_]) ")


@dataclass(frozen=True)
class Ratio:
    hits: int = 0
    total: int = 0

    def __add__(self, other: "Ratio") -> "Ratio":
        return Ratio(self.hits + other.hits, self.total + other.total)

    @property
    def value(self) -> float | None:
        return self.hits / self.total if self.total else None


def normalize(text: str) -> str:
    """Ignore differences that rarely change meaning: ligatures, case, spacing, hyphenation."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "").casefold()
    text = text.translate(LOOKALIKES)
    # A hyphen at a line end may be real or added by typesetting, and the text can't tell us which.
    # So drop hyphens between letters everywhere. Hyphens next to digits stay: 10-20 is not 1020.
    text = re.sub(r"(?<=[^\W\d_])-(?:[ \t]*\n\s*)?(?=[^\W\d_])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def snippets_found(snippets: list[str], text: str) -> Ratio:
    haystack = normalize(text)
    return Ratio(sum(normalize(s) in haystack for s in snippets), len(snippets))


def is_in_order(snippets: list[str], text: str) -> bool:
    """True when every snippet appears, each one after the previous one ends."""
    haystack, position = normalize(text), 0
    for snippet in map(normalize, snippets):
        start = haystack.find(snippet, position)
        if start < 0:
            return False
        position = start + len(snippet)
    return True


def normalize_cell(text: str) -> str:
    """PDFs often have no real space around symbols and superscripts, so parsers differ there."""
    return OPTIONAL_SPACE.sub("", normalize(text))


def _row_matches(expected: list[str], actual: list[str]) -> int:
    pairs = ((normalize_cell(e), normalize_cell(a)) for e, a in zip(expected, actual))
    return sum(bool(e) and e == a for e, a in pairs)


def matching_cells(expected: Table, actual: Table) -> int:
    """Count cells with the right value in the right column of the right row.

    Rows are aligned in order, so one missing or extra row doesn't fail every row below it.
    Columns are strict: a shifted column means values sit under the wrong header.
    """
    previous = [0] * (len(actual.cells) + 1)
    for expected_row in expected.cells:
        current = [0]
        for j, actual_row in enumerate(actual.cells, start=1):
            paired = previous[j - 1] + _row_matches(expected_row, actual_row)
            current.append(max(previous[j], current[j - 1], paired))
        previous = current
    return previous[-1]


def score_tables(expected: list[Table], actual: list[Table]) -> Ratio:
    """Pair tables best match first. Missing tables score 0; extra cells lower the score."""
    candidates = sorted(
        ((matching_cells(e, a), i, j) for i, e in enumerate(expected) for j, a in enumerate(actual)),
        # On a tie, prefer the pair with fewer cells, so an exact match beats a padded one.
        key=lambda c: (-c[0], max(cell_count(expected[c[1]]), cell_count(actual[c[2]])), c[1], c[2]),
    )
    pairs: dict[int, tuple[int, int]] = {}
    used: set[int] = set()
    for hits, i, j in candidates:
        if hits and i not in pairs and j not in used:
            pairs[i] = (j, hits)
            used.add(j)

    score = Ratio()
    for i, table in enumerate(expected):
        if i not in pairs:
            score += Ratio(0, cell_count(table))
            continue
        j, hits = pairs[i]
        score += Ratio(hits, max(cell_count(table), cell_count(actual[j])))
    return score


def _contains_wording(wording: str, text: str) -> bool:
    """Whole-word match, so the fact "5" is not found inside "15", "5.2", "-5", or "5,000"."""
    wording = normalize(wording)
    # A leading "-" is a minus sign unless a word character precedes it, as in the range "3-5".
    number_guard = r"(?<!\d,)(?<!(?<!\w)-)" if wording[:1].isdigit() else ""
    pattern = rf"(?<![\w.]){number_guard}{re.escape(wording)}(?!\w|[.,]\d)"
    return re.search(pattern, text) is not None


def score_figures(figures: list[FigureLabel], descriptions: list[str]) -> Ratio:
    text = normalize("\n".join(descriptions))
    facts = [fact for figure in figures for fact in figure.key_facts]
    return Ratio(sum(any(_contains_wording(w, text) for w in fact) for fact in facts), len(facts))
