"""Find the chunks that best answer a question.

Usage, from the repo root:
    ~/.venvs/rag/bin/python search_pipeline/searching.py "How accurate is GPT-3.5-Turbo with no documents?"
"""

import argparse
import json
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from chunking_pipeline.chunking import MAX_WORDS, OVERLAP_WORDS
from chunking_pipeline.store import ChunkStore
from search_pipeline.embed import MODEL_DIR, RECIPE, load_encoder
from search_pipeline.rank import (
    SearchableChunk,
    fuse,
    load_vectors,
    rank_by_keyword,
    rank_by_meaning,
    searchable_chunks,
)
from search_pipeline.rerank import CANDIDATES, RERANKER_DIR, Score, load_reranker, rerank

STORE_DIR = Path("data/store")
SETTINGS = f"{MAX_WORDS}w-{OVERLAP_WORDS}o"
TOP = 5
PREVIEW = 300  # characters of each chunk to print


@dataclass(frozen=True)
class Result:
    chunk: SearchableChunk
    score: float  # from the reranker. Only good for comparing chunks of the same question


def find_best(
    question: str, question_vector: np.ndarray, chunks: list[SearchableChunk], vectors: np.ndarray, score: Score
) -> list[Result]:
    """Search by meaning and by keyword, combine, and let the reranker pick the best few."""
    ranking = fuse([rank_by_meaning(vectors, question_vector), rank_by_keyword(chunks, question)])
    candidates = ranking[:CANDIDATES]
    scores = dict(zip(candidates, score(question, [chunks[i].model_input for i in candidates]), strict=True))
    return [Result(chunks[i], scores[i]) for i in rerank(candidates, scores, CANDIDATES)[:TOP]]


def search(question: str, store_dir: Path = STORE_DIR, settings: str = SETTINGS) -> list[Result]:
    """Load everything, search once, and return the best few. Raises LookupError if an earlier step is missing."""
    if not (store_dir / "ingestion.db").is_file():
        raise LookupError(f"no ingestion.db in {store_dir}, run data_ingestion_pipeline/ingestion.py first")
    with closing(ChunkStore(store_dir)) as store:
        chunks = searchable_chunks(store.db, settings)
        if not chunks:
            raise LookupError(f"no chunks for {settings}, run chunking_pipeline/chunking.py first")
        vectors = load_vectors(store.db, chunks, RECIPE)

    encode = load_encoder(MODEL_DIR, store_dir)
    question_vector = encode([(question, None)])[0]
    del encode  # both models at once would fill the memory
    return find_best(question, question_vector, chunks, vectors, load_reranker(RERANKER_DIR, store_dir))


def describe(rank: int, result: Result) -> str:
    chunk = result.chunk
    text = " ".join(chunk.body.split())
    lines = [
        f"{rank}. {chunk.source_file} {chunk.pages}, {chunk.kind}, score {result.score:.2f}",
        f"   {chunk.section_path or chunk.title}",
        f"   {text[:PREVIEW]}{'...' if len(text) > PREVIEW else ''}",
    ]
    return "\n".join([*lines, f"   picture: {chunk.image_path}"] if chunk.image_path else lines)


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("question")
    cli.add_argument("--settings", default=SETTINGS, help="which set of chunks to search")
    cli.add_argument("--json", action="store_true", help="print whole chunks as JSON")
    cli.add_argument("--store-dir", type=Path, default=STORE_DIR)
    args = cli.parse_args(argv)
    question = args.question.strip()
    if not question:
        cli.error("the question is empty")
    try:
        results = search(question, args.store_dir, args.settings)
    except LookupError as error:
        cli.error(str(error))

    if args.json:
        print(json.dumps([{"score": r.score, **asdict(r.chunk)} for r in results], ensure_ascii=False, indent=1))
    else:
        print("\n\n".join(describe(rank, result) for rank, result in enumerate(results, start=1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
