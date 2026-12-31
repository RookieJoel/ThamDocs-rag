"""Answer a question from the documents, with file and page for every source.

Usage, from the repo root:
    ~/.venvs/rag/bin/python answer_pipeline/answering.py "How accurate is GPT-3.5-Turbo with no documents?"
"""

import argparse
import sys
from pathlib import Path

if not __package__:  # started as a script, so Python looks for modules in this folder, not the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from answer_pipeline.answer import answer
from answer_pipeline.claude import load_model
from search_pipeline.searching import SETTINGS, STORE_DIR, search


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("question")
    cli.add_argument("--settings", default=SETTINGS, help="which set of chunks to search")
    cli.add_argument("--store-dir", type=Path, default=STORE_DIR)
    args = cli.parse_args(argv)
    question = args.question.strip()
    if not question:
        cli.error("the question is empty")
    try:
        ask = load_model()
        chunks = [result.chunk for result in search(question, args.store_dir, args.settings)]
        reply = answer(question, chunks, args.store_dir, ask)
    except LookupError as error:
        cli.error(str(error))
    except (anthropic.AnthropicError, OSError, RuntimeError) as error:
        print(f"no answer: {error}", file=sys.stderr)
        return 1

    print(reply.text)
    if reply.sources:
        print("\nSources:")
    for number, chunk in enumerate(reply.sources, start=1):
        print(f"[S{number}] {chunk.source_file} {chunk.pages}, {chunk.kind}: {chunk.section_path or chunk.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
