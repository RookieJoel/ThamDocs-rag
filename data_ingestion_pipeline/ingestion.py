"""Turn every PDF in data/raw into text, tables and figures in data/store.

Usage, from the repo root: ~/.venvs/rag/bin/python data_ingestion_pipeline/ingestion.py
"""

import argparse
import hashlib
import logging
import sys
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_ingestion_pipeline.checks import check_pages
from data_ingestion_pipeline.parse import Parser, load_docling
from data_ingestion_pipeline.store import Store

# Change this when parse.py or checks.py starts to give different output. Every PDF is then parsed again.
PIPELINE_VERSION = "1"
RAW_DIR = Path("data/raw")
STORE_DIR = Path("data/store")

log = logging.getLogger("ingestion")


def find_pdfs(raw_dir: Path) -> list[Path]:
    """macOS adds a "._name.pdf" companion to each file on an exFAT drive. Those are not PDFs."""
    return sorted(
        path for path in raw_dir.rglob("*") if path.suffix.lower() == ".pdf" and not path.name.startswith("._")
    )


def content_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def ingest(raw_dir: Path, store: Store, load_parser: Callable[[], Parser]) -> Counter[str]:
    """Store every new PDF and count the outcomes. One bad file doesn't stop the rest."""
    outcomes = Counter(stored=0, skipped=0, failed=0)
    store.remove_unused_images()  # from a run that was killed

    pending: dict[str, Path] = {}
    for pdf in find_pdfs(raw_dir):
        try:
            doc_id = content_hash(pdf)
        except OSError:
            log.exception("failed %s: cannot read the file", pdf.name)
            outcomes["failed"] += 1
            continue
        if doc_id in pending or store.is_stored(doc_id, PIPELINE_VERSION):
            outcomes["skipped"] += 1
        else:
            pending[doc_id] = pdf
    if not pending:
        return outcomes

    parse = load_parser()
    for doc_id, pdf in pending.items():
        log.info("parsing %s", pdf.name)
        try:
            document = parse(pdf)
            store.save(doc_id, pdf.name, PIPELINE_VERSION, document, check_pages(document))
            outcomes["stored"] += 1
        except Exception as error:  # parsers raise many types; record each one and move on
            log.exception("failed %s", pdf.name)
            store.record_failure(doc_id, pdf.name, PIPELINE_VERSION, f"{type(error).__name__}: {error}")
            outcomes["failed"] += 1
    store.remove_unused_images()  # from versions this run replaced
    return outcomes


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    cli.add_argument("--store-dir", type=Path, default=STORE_DIR)
    args = cli.parse_args(argv)
    if not args.raw_dir.is_dir():
        cli.error(f"no folder at {args.raw_dir}")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    with closing(Store(args.store_dir)) as store:
        outcomes = ingest(args.raw_dir, store, load_docling)
        quarantined = store.quarantined_pages()

    log.info("%(stored)d stored, %(skipped)d skipped, %(failed)d failed", outcomes)
    log.info("%d quarantined page(s) in the store", len(quarantined))
    for source_name, page_no, reasons in quarantined:
        log.warning("%s p%d: %s", source_name, page_no, "; ".join(reasons))
    return 1 if outcomes["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
