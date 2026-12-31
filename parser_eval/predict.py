"""Run one parser on every labeled page and save its output for scoring.

Usage: python -m parser_eval.predict docling
"""

import argparse
import sys
import time
from pathlib import Path

from parser_eval.adapters import ADAPTERS, Adapter, Extraction
from parser_eval.schema import PageLabel, PagePrediction, load_pages
from parser_eval.score import EVAL_DIR

RAW_DIR = Path("data/raw")


def predict_page(adapter: Adapter, label: PageLabel, raw_dir: Path) -> PagePrediction:
    pdf = raw_dir / label.source_file
    if not pdf.is_file():
        raise FileNotFoundError(f"no PDF at {pdf}")
    start = time.perf_counter()
    extraction: Extraction = adapter(pdf, label.page)
    seconds = time.perf_counter() - start
    return PagePrediction(
        page_id=label.page_id, text=extraction.text, tables=extraction.tables, seconds=round(seconds, 3)
    )


def clear_predictions(output_dir: Path) -> None:
    """Remove earlier output, so a failed or interrupted run can't be scored with old results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.json"):
        path.unlink(missing_ok=True)  # exFAT: deleting a file also deletes its "._" companion


def predict_all(adapter: Adapter, labels: dict[str, PageLabel], raw_dir: Path, output_dir: Path) -> list[str]:
    """Write one file per page and return the failures. One bad page doesn't stop the rest."""
    failures: list[str] = []
    for page_id, label in labels.items():
        path = output_dir / f"{page_id}.json"
        try:
            prediction = predict_page(adapter, label, raw_dir)
        except Exception as error:  # parsers raise many types; report each one and move on
            failures.append(f"{page_id}: {type(error).__name__}: {error}")
            continue
        path.write_text(prediction.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return failures


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("parser", choices=list(ADAPTERS))
    cli.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    cli.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = cli.parse_args()

    try:
        labels = load_pages(args.eval_dir / "labels", PageLabel)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not labels:
        print("error: no labels found; create one with parser_eval.new_label", file=sys.stderr)
        return 1

    output_dir = args.eval_dir / "predictions" / args.parser
    clear_predictions(output_dir)  # before loading the parser, which can fail too
    failures = predict_all(ADAPTERS[args.parser](), labels, args.raw_dir, output_dir)
    for failure in failures:
        print(f"error: {failure}", file=sys.stderr)
    print(f"Saved {len(labels) - len(failures)} of {len(labels)} page(s) to {output_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
