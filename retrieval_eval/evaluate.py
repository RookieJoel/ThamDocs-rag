"""Compare chunk settings on the test questions. Everything but the chunks stays the same.

Usage, from the repo root:
    ~/.venvs/rag/bin/python retrieval_eval/evaluate.py 400w-50o 200w-50o
"""

import argparse
import json
import sys
import time
from contextlib import closing
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking_pipeline.split import word_count
from chunking_pipeline.store import ChunkStore
from retrieval_eval.saved_scores import SavedScores
from retrieval_eval.score import TOP, first_hit, load_questions, sources_found, summarize
from search_pipeline.embed import MODEL_DIR, RECIPE, embed_missing, load_encoder
from search_pipeline.rank import fuse, load_vectors, rank_by_keyword, rank_by_meaning, searchable_chunks
from search_pipeline.rerank import CANDIDATES, RERANKER_DIR, load_reranker, rerank

SEARCHES = ("both", "meaning", "keyword")
RERANKED = ("both", "keyword")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("settings", nargs="+")
    cli.add_argument("--store-dir", type=Path, default=Path("data/store"))
    cli.add_argument("--questions", type=Path, default=Path("data/eval/questions.json"))
    cli.add_argument("--rerank", action="store_true", help=f"also rerank the top {CANDIDATES}")
    cli.add_argument("--reranker-dir", type=Path, default=RERANKER_DIR)
    cli.add_argument("--output", type=Path, default=Path("data/eval/retrieval-results.json"))
    args = cli.parse_args(argv)
    if not (args.store_dir / "ingestion.db").is_file():
        cli.error(f"no ingestion.db in {args.store_dir}")

    questions = load_questions(args.questions)
    searches = [*SEARCHES, *(f"{search}+rerank" for search in RERANKED if args.rerank)]
    results = []
    score = None
    with closing(ChunkStore(args.store_dir)) as store:
        chunk_sets = {settings: searchable_chunks(store.db, settings) for settings in args.settings}
        if empty := [settings for settings, chunks in chunk_sets.items() if not chunks]:
            cli.error(f"no chunks for {', '.join(empty)}, run chunking_pipeline/chunking.py first")
        encode = load_encoder(MODEL_DIR, args.store_dir)
        started = time.monotonic()
        count = embed_missing(store.db, RECIPE, encode)
        print(f"filled in {count} vectors in {time.monotonic() - started:.0f} s")
        question_vectors = [encode([(question.text, None)])[0] for question in questions]
        del encode  # both models at once would fill the memory
        if args.rerank:
            reranker = load_reranker(args.reranker_dir, args.store_dir)
            score = SavedScores(reranker, args.store_dir / "rerank-scores.json", args.reranker_dir.name)

        for settings, chunks in chunk_sets.items():
            vectors = load_vectors(store.db, chunks, RECIPE)
            for question, question_vector in zip(questions, question_vectors, strict=True):
                meaning = rank_by_meaning(vectors, question_vector)
                keyword = rank_by_keyword(chunks, question.text)
                rankings = {"both": fuse([meaning, keyword]), "meaning": meaning, "keyword": keyword}
                if score:
                    wanted = dict.fromkeys(index for search in RERANKED for index in rankings[search][:CANDIDATES])
                    items = [chunks[index].model_input for index in wanted]
                    scores = dict(zip(wanted, score(question.text, items), strict=True))
                    rankings |= {f"{s}+rerank": rerank(rankings[s], scores, CANDIDATES) for s in RERANKED}
                for search in searches:
                    ranked = [chunks[index] for index in rankings[search]]
                    results.append({
                        "settings": settings,
                        "search": search,
                        "question": question.id,
                        "type": question.type,
                        "rank": first_hit(ranked, question.sources),
                        "sources_found": sources_found(ranked[:TOP], question.sources),
                        "words": sum(word_count(chunk.body) for chunk in ranked[:TOP]),
                        "top": [chunk.chunk_id for chunk in ranked[:TOP]],
                    })

    args.output.write_text(json.dumps(results, indent=1) + "\n")
    print(f"{'settings':<22}{'search':<16}hit@5    MRR    recall@5  words in top 5")
    for search in searches:
        for settings in args.settings:
            rows = [r for r in results if (r["settings"], r["search"]) == (settings, search)]
            hits, mrr = summarize([r["rank"] for r in rows])
            recall, words = (sum(r[key] for r in rows) / len(rows) for key in ("sources_found", "words"))
            print(f"{settings:<22}{search:<16}{hits}/{len(rows)}    {mrr:.3f}  {recall:.2f}      {words:.0f}")
    if score and score.chunks_read:
        mean = score.seconds / score.chunks_read
        print(f"reranking took {mean:.2f} s per chunk, {mean * CANDIDATES:.1f} s for {CANDIDATES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
