"""Cut every stored document into chunks.

Usage, from the repo root: ~/.venvs/rag/bin/python chunking_pipeline/chunking.py
"""

import argparse
import logging
import re
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from chunking_pipeline.chunker import chunk_document
from chunking_pipeline.split import make_splitter, word_count
from chunking_pipeline.store import ChunkStore

STORE_DIR = Path("data/store")
MAX_WORDS = 400
OVERLAP_WORDS = 50
GRID_LINES = re.compile(r"\| --- |\|")  # the Markdown of a table, which isn't words

log = logging.getLogger("chunking")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--store-dir", type=Path, default=STORE_DIR)
    cli.add_argument("--max-words", type=int, default=MAX_WORDS)
    cli.add_argument("--overlap", type=int, default=OVERLAP_WORDS)
    args = cli.parse_args(argv)
    if not (args.store_dir / "ingestion.db").is_file():
        cli.error(f"no ingestion.db in {args.store_dir}, run data_ingestion_pipeline/ingestion.py first")
    try:
        split = make_splitter(args.max_words, args.overlap)
    except ValueError as error:
        cli.error(str(error))
    settings = f"{args.max_words}w-{args.overlap}o"

    def image_size(image_path: str) -> tuple[int, int]:
        with Image.open(args.store_dir / image_path) as image:
            return image.size

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    totals: Counter[str] = Counter()
    with closing(ChunkStore(args.store_dir)) as store:
        for doc_id, source_name in store.documents():
            chunks = chunk_document(doc_id, store.elements(doc_id), split, settings, image_size)
            added, deleted = store.save(doc_id, settings, chunks)
            totals.update({"chunks": len(chunks), "added": added, "deleted": deleted})
            totals.update(chunk.kind.value for chunk in chunks)
            for chunk in chunks:
                if (words := word_count(GRID_LINES.sub(" ", chunk.body))) > args.max_words:
                    log.warning("%s p%d: %s chunk has %d words", source_name, chunk.page_start, chunk.kind, words)
    log.info(
        "%s: %d chunks (%d text, %d table, %d figure), %d added, %d deleted",
        settings, *(totals[key] for key in ("chunks", "text", "table", "figure", "added", "deleted")),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
