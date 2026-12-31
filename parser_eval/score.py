"""Score one parser's output against the verified labels.

Usage: python3 -m parser_eval.score docling
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from parser_eval.metrics import Ratio, is_in_order, score_figures, score_tables, snippets_found
from parser_eval.schema import PageLabel, PagePrediction, load_pages

EVAL_DIR = Path("data/eval")

# Starting targets. Adjust them once you have real results.
TARGETS = {
    "table cells": 0.95,
    "reading order": 0.95,
    "figure facts": 0.85,
    "bad pages caught": 0.90,
}


@dataclass(frozen=True)
class PageResult:
    page_id: str
    scores: dict[str, Ratio] = field(default_factory=dict)


def score_page(label: PageLabel, prediction: PagePrediction | None) -> PageResult:
    """A missing prediction scores as empty output, so crashes can't raise a parser's average."""
    output = prediction or PagePrediction(page_id=label.page_id)
    scores: dict[str, Ratio] = {}
    if label.reading_order:
        scores["reading order"] = Ratio(int(is_in_order(label.reading_order, output.text)), 1)
        scores["text snippets"] = snippets_found(label.reading_order, output.text)
    if label.tables:
        scores["table cells"] = score_tables(label.tables, output.tables)
    if label.figures:
        scores["figure facts"] = score_figures(label.figures, output.figure_descriptions)
    if label.should_flag:
        scores["bad pages caught"] = Ratio(int(output.flagged), 1)
    else:
        scores["good pages kept"] = Ratio(int(prediction is not None and not output.flagged), 1)
    return PageResult(label.page_id, scores)


def total_scores(results: list[PageResult]) -> dict[str, Ratio]:
    names = dict.fromkeys(name for result in results for name in result.scores)
    return {
        name: sum((r.scores[name] for r in results if name in r.scores), Ratio()) for name in names
    }


def format_report(
    parser: str,
    labels: dict[str, PageLabel],
    predictions: dict[str, PagePrediction],
) -> str:
    results = [score_page(label, predictions.get(page_id)) for page_id, label in labels.items()]
    missing = [page_id for page_id in labels if page_id not in predictions]
    lines = [f"Parser: {parser}   Pages: {len(labels)}   Missing output: {len(missing)}", ""]
    for name, ratio in total_scores(results).items():
        target = TARGETS.get(name)
        verdict = "" if target is None else f"target {target:.0%}  {'PASS' if ratio.value >= target else 'FAIL'}"
        lines.append(f"{name:<18}{ratio.value:>7.1%}  ({ratio.hits}/{ratio.total})  {verdict}".rstrip())

    timings = [predictions[p].seconds for p in labels if p in predictions]
    known = [seconds for seconds in timings if seconds is not None]
    if known:
        lines.append(f"{'seconds per page':<18}{sum(known) / len(known):>7.2f}  ({len(known)} timed)")

    imperfect = [r for r in results if any(s.hits < s.total for s in r.scores.values())]
    if imperfect:
        lines += ["", "Pages to inspect:"]
    for result in imperfect:
        details = ", ".join(f"{n} {s.hits}/{s.total}" for n, s in result.scores.items() if s.hits < s.total)
        suffix = " (no output)" if result.page_id in missing else ""
        lines.append(f"  {result.page_id}: {details}{suffix}")
    return "\n".join(lines)


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("parser", help="folder name under data/eval/predictions/")
    cli.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    args = cli.parse_args()

    predictions_dir = args.eval_dir / "predictions" / args.parser
    if not predictions_dir.is_dir():
        print(f"error: no predictions folder at {predictions_dir}", file=sys.stderr)
        return 1
    try:
        all_labels = load_pages(args.eval_dir / "labels", PageLabel)
        predictions = load_pages(predictions_dir, PagePrediction)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    labels = {page_id: label for page_id, label in all_labels.items() if label.verified}
    skipped = len(all_labels) - len(labels)
    if skipped:
        print(f"Skipping {skipped} unverified label(s).", file=sys.stderr)
    if not labels:
        print("error: no verified labels to score", file=sys.stderr)
        return 1
    print(format_report(args.parser, labels, predictions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
