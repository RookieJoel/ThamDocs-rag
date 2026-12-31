"""Tests for the real adapters. They skip when the parser isn't installed. No models are loaded."""

from types import SimpleNamespace

import pytest

from parser_eval.adapters import ADAPTERS


def write_pdf(path, pages):
    """Write a minimal PDF whose pages have the given content streams."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, content in enumerate(pages):
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    body, offsets = "%PDF-1.4\n", []
    for number, item in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{item}\nendobj\n"
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    trailer = f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF\n"
    path.write_bytes(f"{body}xref\n0 {size}\n0000000000 65535 f \n{xref}{trailer}".encode("ascii"))
    return path


def test_pdfplumber_reads_the_requested_page_and_its_table(tmp_path):
    pytest.importorskip("pdfplumber")
    ruled_table = (
        "50 200 100 20 re S 150 200 100 20 re S "
        "BT /F1 10 Tf 55 206 Td (alpha one) Tj ET BT /F1 10 Tf 155 206 Td (14) Tj ET"
    )
    pdf = write_pdf(tmp_path / "doc.pdf", ["BT /F1 10 Tf 50 250 Td (page one) Tj ET", ruled_table])
    extract = ADAPTERS["pdfplumber"]()
    assert extract(pdf, 1).text == "page one"
    assert extract(pdf, 1).tables == []
    assert [table.cells for table in extract(pdf, 2).tables] == [[["alpha one", "14"]]]


@pytest.fixture
def fake_converter(monkeypatch):
    """Replace Docling's converter with one that records its options and returns a set result."""
    pytest.importorskip("docling")
    from docling import document_converter
    from docling.datamodel.base_models import ConversionStatus

    grid = [[SimpleNamespace(text="ID"), SimpleNamespace(text=" Name ")]]
    document = SimpleNamespace(
        export_to_text=lambda: "body", tables=[SimpleNamespace(data=SimpleNamespace(grid=grid))]
    )
    state = SimpleNamespace(
        result=SimpleNamespace(status=ConversionStatus.SUCCESS, errors=[], document=document),
        options=None,
        page_range=None,
    )

    class FakeConverter:
        def __init__(self, format_options):
            (option,) = format_options.values()
            state.options = option.pipeline_options

        def initialize_pipeline(self, _format):
            pass

        def convert(self, _pdf, page_range):
            state.page_range = page_range
            return state.result

    monkeypatch.setattr(document_converter, "DocumentConverter", FakeConverter)
    return state


@pytest.mark.parametrize(
    ("name", "kind"), [("docling", "docling_tableformer"), ("docling-v2", "docling_tableformer_v2")]
)
def test_docling_uses_the_named_table_model_and_page(fake_converter, tmp_path, name, kind):
    extraction = ADAPTERS[name]()(tmp_path / "doc.pdf", 7)
    assert fake_converter.options.table_structure_options.kind == kind
    assert fake_converter.page_range == (7, 7)
    assert extraction.text == "body"
    assert extraction.tables[0].cells == [["ID", "Name"]]


def test_docling_partial_result_is_a_failure(fake_converter, tmp_path):
    from docling.datamodel.base_models import ConversionStatus

    fake_converter.result.status = ConversionStatus.PARTIAL_SUCCESS
    fake_converter.result.errors = [SimpleNamespace(error_message="ocr stage failed")]
    with pytest.raises(RuntimeError, match="ocr stage failed"):
        ADAPTERS["docling"]()(tmp_path / "doc.pdf", 1)
