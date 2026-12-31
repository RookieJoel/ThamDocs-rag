"""Give every new chunk a vector. Run it after chunking.

Usage, from the repo root: ~/.venvs/rag/bin/python search_pipeline/embedding.py
"""

import argparse
import sys
from contextlib import closing
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking_pipeline.store import ChunkStore
from search_pipeline.embed import MODEL_DIR, RECIPE, embed_missing, load_encoder


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--store-dir", type=Path, default=Path("data/store"))
    args = cli.parse_args(argv)
    if not (args.store_dir / "ingestion.db").is_file():
        cli.error(f"no ingestion.db in {args.store_dir}, run data_ingestion_pipeline/ingestion.py first")

    with closing(ChunkStore(args.store_dir)) as store:
        count = embed_missing(store.db, RECIPE, load_encoder(MODEL_DIR, args.store_dir))
    print(f"filled in {count} vectors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
