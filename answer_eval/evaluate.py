"""Answer every test question and score what code can score. Someone still has to judge if each answer is right.

Usage, from the repo root:
    ~/.venvs/rag/bin/python answer_eval/evaluate.py [--model claude-haiku-5-5 --output data/eval/answers-haiku.json]
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from answer_pipeline.answer import answer
from answer_pipeline.claude import MODEL, Ask, load_model
from chunking_pipeline.store import ChunkStore
from retrieval_eval.saved_scores import SavedScores
from retrieval_eval.score import first_hit, load_questions
from search_pipeline.embed import MODEL_DIR, RECIPE, Item, load_encoder
from search_pipeline.rank import SearchableChunk, load_vectors, searchable_chunks
from search_pipeline.rerank import RERANKER_DIR, load_reranker
from search_pipeline.searching import SETTINGS, STORE_DIR, find_best

AT_ONCE = 5  # questions sent to Claude at the same time


def find_chunks(texts: list[str], store_dir: Path) -> list[list[SearchableChunk]]:
    """The best chunks for each question. Reranker scores are saved, so only a new question loads the reranker."""
    with closing(ChunkStore(store_dir)) as store:
        chunks = searchable_chunks(store.db, SETTINGS)
        vectors = load_vectors(store.db, chunks, RECIPE)
    encode = load_encoder(MODEL_DIR, store_dir)
    question_vectors = [encode([(text, None)])[0] for text in texts]
    del encode  # both models at once would fill the memory
    loaded = []

    def score(question: str, items: list[Item]) -> list[float]:
        if not loaded:
            loaded.append(load_reranker(RERANKER_DIR, store_dir))
        return loaded[0](question, items)

    saved = SavedScores(score, store_dir / "rerank-scores.json", RERANKER_DIR.name)
    return [
        [result.chunk for result in find_best(text, vector, chunks, vectors, saved)]
        for text, vector in zip(texts, question_vectors, strict=True)
    ]


def run_one(question: str, chunks: list[SearchableChunk], store_dir: Path, ask: Ask) -> dict:
    usage = {}

    def counted(system, content):
        message = ask(system, content)
        usage.update(input_tokens=message.usage.input_tokens, output_tokens=message.usage.output_tokens)
        return message

    try:
        reply = answer(question, chunks, store_dir, counted)
    except (anthropic.AnthropicError, OSError, RuntimeError) as error:
        return {"error": str(error), **usage}
    cited = [f"{chunk.source_file} {chunk.pages} {chunk.kind}" for chunk in reply.sources]
    return {"answer": reply.text, "found": reply.found, "cited": cited, "sources": reply.sources, **usage}


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--model", default=MODEL)
    cli.add_argument("--questions", type=Path, default=Path("data/eval/questions.json"))
    cli.add_argument("--unanswerable", type=Path, default=Path("data/eval/questions-unanswerable.json"))
    cli.add_argument("--store-dir", type=Path, default=STORE_DIR)
    cli.add_argument("--output", type=Path, default=Path("data/eval/answers.json"))
    args = cli.parse_args(argv)

    expected = {item["id"]: item["answer"] for item in json.loads(args.questions.read_text())}
    answerable = load_questions(args.questions)
    unanswerable = json.loads(args.unanswerable.read_text())
    texts = [question.text for question in answerable] + [item["question"] for item in unanswerable]
    ask = load_model(args.model)
    found = find_chunks(texts, args.store_dir)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        replies = list(pool.map(lambda text, chunks: run_one(text, chunks, args.store_dir, ask), texts, found))

    rows = []
    for index, (text, chunks, reply) in enumerate(zip(texts, found, replies, strict=True)):
        sources = reply.pop("sources", [])
        if index < len(answerable):
            question = answerable[index]
            row = {"id": question.id, "type": question.type, "expected": expected[question.id],
                   "search_found_it": first_hit(chunks, question.sources) is not None,
                   "cites_a_listed_source": first_hit(sources, question.sources) is not None}
        else:
            row = {"id": unanswerable[index - len(answerable)]["id"], "type": "unanswerable", "expected": None}
        rows.append({**row, "question": text, **reply})
    args.output.write_text(json.dumps({"model": args.model, "rows": rows}, ensure_ascii=False, indent=1) + "\n")

    done = [row for row in rows if "error" not in row]
    good = [row for row in done if row["type"] != "unanswerable"]
    traps = [row for row in done if row["type"] == "unanswerable"]
    print(f"answered: {sum(row['found'] for row in good)}/{len(good)}")
    print(f"cites a source from the answer key: {sum(row['cites_a_listed_source'] for row in good)}/{len(good)}")
    print(f"refused the unanswerable: {sum(not row['found'] for row in traps)}/{len(traps)}")
    print(f"errors: {len(rows) - len(done)}")
    tokens = [sum(row.get(key, 0) for row in rows) for key in ("input_tokens", "output_tokens")]
    print(f"tokens: {tokens[0]} in, {tokens[1]} out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
