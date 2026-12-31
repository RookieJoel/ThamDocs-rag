"""One adapter per parser. Each turns a single PDF page into text and tables.

A factory loads its parser once and returns the function that reads pages, so model loading is not
counted in the time per page. Parsers are imported inside the factories: scoring needs none of them.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from parser_eval.schema import Table


@dataclass(frozen=True)
class Extraction:
    text: str = ""
    tables: list[Table] = field(default_factory=list)


# pdfplumber's fixed 3-point gap glues words together in small type; scale the gap with font size.
WORD_GAP_RATIO = 0.15

Adapter = Callable[[Path, int], Extraction]


def clean_cells(rows: list[list[str | None]]) -> list[list[str]]:
    return [[(cell or "").strip() for cell in row] for row in rows]


def load_pdfplumber() -> Adapter:
    """Cheap baseline. Tables are found from ruled lines only, which is pdfplumber's default."""
    import pdfplumber

    table_settings = {"text_x_tolerance_ratio": WORD_GAP_RATIO}

    def extract(pdf: Path, page: int) -> Extraction:
        with pdfplumber.open(pdf) as document:
            source = document.pages[page - 1]
            tables = [Table(cells=clean_cells(rows)) for rows in source.extract_tables(table_settings)]
            return Extraction(text=source.extract_text(x_tolerance_ratio=WORD_GAP_RATIO), tables=tables)

    return extract


def load_docling(use_table_model_v2: bool = False) -> Adapter:
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureV2Options
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    if use_table_model_v2:
        options.table_structure_options = TableStructureV2Options()
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    converter.initialize_pipeline(InputFormat.PDF)

    def extract(pdf: Path, page: int) -> Extraction:
        result = converter.convert(pdf, page_range=(page, page))
        if result.status != ConversionStatus.SUCCESS:
            reasons = "; ".join(error.error_message for error in result.errors)
            raise RuntimeError(f"docling returned {result.status.value}: {reasons}")
        document = result.document
        # The grid repeats a merged cell in every position it covers, as the labels do.
        grids = ([[cell.text for cell in row] for row in table.data.grid] for table in document.tables)
        return Extraction(text=document.export_to_text(), tables=[Table(cells=clean_cells(g)) for g in grids])

    return extract


ADAPTERS: dict[str, Callable[[], Adapter]] = {
    "pdfplumber": load_pdfplumber,
    "docling": load_docling,
    "docling-v2": lambda: load_docling(use_table_model_v2=True),
}
