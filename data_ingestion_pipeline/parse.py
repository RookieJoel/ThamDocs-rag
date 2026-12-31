"""Read a PDF with Docling and turn the result into our own elements."""

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

from docling_core.types.doc import (
    DoclingDocument,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
    TitleItem,
)

from data_ingestion_pipeline.models import Element, ElementKind, ParsedDocument

Parser = Callable[[Path], ParsedDocument]


def load_docling() -> Parser:
    """Load the models once and return the function that reads a PDF. Docling's own imports take seconds."""
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(generate_picture_images=True, images_scale=2.0)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    converter.initialize_pipeline(InputFormat.PDF)

    def parse(pdf: Path) -> ParsedDocument:
        result = converter.convert(pdf)
        if result.status != ConversionStatus.SUCCESS:  # Docling returns what it has when some pages fail
            reasons = "; ".join(error.error_message for error in result.errors)
            raise RuntimeError(f"docling returned {result.status.value}: {reasons}")
        return ParsedDocument(page_count=result.input.page_count, elements=to_elements(result.document))

    return parse


def to_elements(document: DoclingDocument) -> tuple[Element, ...]:
    items = [item for item, _level in document.iterate_items()]
    owned_captions = {
        caption.cref for item in items if isinstance(item, TableItem | PictureItem) for caption in item.captions
    }
    elements: list[Element] = []
    section = ""
    for item in items:
        if item.self_ref in owned_captions:
            continue
        cells = image = None
        if isinstance(item, TableItem):
            kind, content = ElementKind.TABLE, item.caption_text(document)
            # The grid repeats a merged cell in every position it covers.
            cells = tuple(tuple(cell.text.strip() for cell in row) for row in item.data.grid)
        elif isinstance(item, PictureItem):
            kind, content = ElementKind.FIGURE, item.caption_text(document)
            image = to_png(item, document)
        elif isinstance(item, TextItem):
            # Docling leaves a formula's text empty and keeps the raw characters in `orig`.
            kind, content = ElementKind.TEXT, item.text or item.orig
            if isinstance(item, SectionHeaderItem | TitleItem):
                section = content
        else:
            raise TypeError(f"no rule for a Docling {type(item).__name__}")
        # An item that continues on the next page belongs to the page it starts on.
        elements.append(Element(len(elements), item.prov[0].page_no, kind, section, content, cells, image))
    return tuple(elements)


def to_png(picture: PictureItem, document: DoclingDocument) -> bytes | None:
    image = picture.get_image(document)
    if image is None:
        return None
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()
