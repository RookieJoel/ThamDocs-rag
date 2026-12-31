import pytest

from data_ingestion_pipeline.checks import check_pages
from data_ingestion_pipeline.models import Element, ElementKind, PageStatus, ParsedDocument


def reasons_for(*elements: Element) -> tuple[str, ...]:
    (page,) = check_pages(ParsedDocument(page_count=1, elements=elements))
    return page.reasons


def text(content, position=0, page_no=1):
    return Element(position, page_no, ElementKind.TEXT, "Intro", content)


def table(*rows, content=""):
    return Element(0, 1, ElementKind.TABLE, "Results", content, cells=rows)


@pytest.mark.parametrize(
    "cell", ["0.422±.008 0.291±.018", "0.422 ± .008 0.291 ± .018", "7/4 1.8", "14889 2080", ".85 .90", "42 43 44"]
)
def test_several_numbers_in_one_cell_are_packed(cell):
    (reason,) = reasons_for(table(("Model", "Score"), ("A", cell)))
    assert reason.startswith("packed cells") and cell in reason


@pytest.mark.parametrize(
    "cell",
    ["55.6 ± 2.7", "86.6% ± 6.8", "-12.4% ± 1.9", "< 1.5949", "51.70 C", "10,000", "", "GPT 4 on 3 tasks"],
)
def test_one_value_in_a_cell_is_not_packed(cell):
    assert reasons_for(table(("Model", "Score"), ("A", cell))) == ()


def test_row_numbers_glued_to_the_next_column_are_flagged():
    names = ("ID", "1 Post sensitive files online", "2 Untrusted installation", "3 Delete")
    (reason,) = reasons_for(table(*((name, "14") for name in names)))
    assert reason.startswith("glued row numbers") and "1 Post sensitive files online" in reason


@pytest.mark.parametrize(
    "column",
    [
        ("1 Post files", "2 Install"),  # only two rows
        ("1 Post files", "Install", "2 Delete", "Move", "3 Copy"),  # not consecutive rows
        ("10 documents", "20 documents", "30 documents"),  # real quantities, not a count
        ("1", "2", "3"),  # row numbers in their own column
    ],
)
def test_other_numbered_columns_are_not_glued(column):
    assert reasons_for(table(*((cell, "x") for cell in column))) == ()


@pytest.mark.parametrize("bad", ["\ufffd", "\ue001", "(cid:12)"])
def test_unreadable_characters_are_garbled_beyond_a_small_tolerance(bad):
    (reason,) = reasons_for(text(bad * 20))
    assert reason.startswith("garbled text")
    assert reasons_for(table(("a", bad * 20))) != ()
    assert reasons_for(text(f"One odd bullet {bad} in a normal paragraph")) == ()


def test_a_page_with_nothing_readable_has_no_content():
    assert reasons_for() == ("no content",)
    assert reasons_for(text("  ")) == ("no content",)
    assert reasons_for(Element(0, 1, ElementKind.FIGURE, "", "", image=b"png")) == ()


def test_every_page_gets_a_record_and_only_the_bad_ones_are_quarantined():
    elements = (text("fine", 0, page_no=1), text("\ufffd" * 20, 1, page_no=3))
    pages = check_pages(ParsedDocument(page_count=4, elements=elements))
    assert [(page.page_no, page.status) for page in pages] == [
        (1, PageStatus.OK),
        (2, PageStatus.QUARANTINED),
        (3, PageStatus.QUARANTINED),
        (4, PageStatus.QUARANTINED),
    ]
