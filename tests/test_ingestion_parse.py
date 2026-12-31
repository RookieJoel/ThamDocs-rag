"""Docling documents are built by hand and its converter is replaced, so no models are loaded."""

from io import BytesIO
from types import SimpleNamespace

import pytest

pytest.importorskip("docling")

from docling import document_converter
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    TableCell,
    TableData,
)
from PIL import Image

from data_ingestion_pipeline.models import ElementKind
from data_ingestion_pipeline.parse import load_docling


def on_page(page_no):
    return ProvenanceItem(page_no=page_no, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))


def table_with_merged_header():
    def cell(value, row, start, end):
        return TableCell(
            text=value,
            col_span=end - start,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=start,
            end_col_offset_idx=end,
        )

    cells = [cell("Scores ", 0, 0, 2), cell("A", 1, 0, 1), cell("14", 1, 1, 2)]
    return TableData(num_rows=2, num_cols=2, table_cells=cells)


@pytest.fixture
def convert(monkeypatch):
    """Return a function that runs the real parser on a hand-made Docling result."""

    def run(document, page_count=1, status=ConversionStatus.SUCCESS, errors=()):
        result = SimpleNamespace(
            status=status, errors=errors, document=document, input=SimpleNamespace(page_count=page_count)
        )
        converter = SimpleNamespace(initialize_pipeline=lambda _format: None, convert=lambda _pdf: result)
        monkeypatch.setattr(document_converter, "DocumentConverter", lambda format_options: converter)
        return load_docling()("any.pdf")

    return run


@pytest.fixture
def document():
    return DoclingDocument(name="doc")


def test_elements_follow_reading_order_under_their_nearest_heading(convert, document):
    document.add_text(DocItemLabel.TEXT, "Before any heading", prov=on_page(1))
    document.add_title("The title", prov=on_page(1))
    document.add_text(DocItemLabel.TEXT, "Abstract", prov=on_page(1))
    document.add_heading("Method", prov=on_page(2))
    document.add_text(DocItemLabel.TEXT, "We did it", prov=on_page(2))

    parsed = convert(document, page_count=3)

    assert parsed.page_count == 3
    assert [(e.position, e.page_no, e.section, e.content) for e in parsed.elements] == [
        (0, 1, "", "Before any heading"),
        (1, 1, "The title", "The title"),
        (2, 1, "The title", "Abstract"),
        (3, 2, "Method", "Method"),
        (4, 2, "Method", "We did it"),
    ]


def test_captions_belong_to_their_table_or_figure_and_are_not_repeated_as_text(convert, document):
    table_caption = document.add_text(DocItemLabel.CAPTION, "Table 1: scores", prov=on_page(1))
    document.add_table(table_with_merged_header(), caption=table_caption, prov=on_page(1))
    image = ImageRef.from_pil(Image.new("RGB", (4, 3), "red"), dpi=72)
    figure_caption = document.add_text(DocItemLabel.CAPTION, "Figure 1: a chart", prov=on_page(1))
    document.add_picture(image=image, caption=figure_caption, prov=on_page(1))
    document.add_text(DocItemLabel.CAPTION, "Figure 2: nobody owns this", prov=on_page(1))

    table, figure, loose_caption = convert(document).elements

    assert (table.kind, table.content) == (ElementKind.TABLE, "Table 1: scores")
    assert table.cells == (("Scores", "Scores"), ("A", "14"))
    assert (figure.kind, figure.content) == (ElementKind.FIGURE, "Figure 1: a chart")
    with Image.open(BytesIO(figure.image)) as saved:
        assert (saved.format, saved.size) == ("PNG", (4, 3))
    assert (loose_caption.kind, loose_caption.content) == (ElementKind.TEXT, "Figure 2: nobody owns this")


def test_item_that_spans_pages_belongs_to_its_first_page(convert, document):
    paragraph = document.add_text(DocItemLabel.TEXT, "Starts on two, ends on three", prov=on_page(2))
    paragraph.prov.append(on_page(3))
    (element,) = convert(document, page_count=3).elements
    assert element.page_no == 2


def test_formula_docling_could_not_decode_keeps_its_raw_text(convert, document):
    document.add_text(DocItemLabel.FORMULA, "", orig="E = mc2", prov=on_page(1))
    assert [element.content for element in convert(document).elements] == ["E = mc2"]


def test_partial_result_is_a_failure(convert, document):
    document.add_text(DocItemLabel.TEXT, "Only half of it", prov=on_page(1))
    errors = [SimpleNamespace(error_message="page 2 timed out")]
    with pytest.raises(RuntimeError, match="page 2 timed out"):
        convert(document, status=ConversionStatus.PARTIAL_SUCCESS, errors=errors)
