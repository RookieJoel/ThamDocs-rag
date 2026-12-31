# Parser test set

Compares PDF parsers on hand-checked pages. Run commands from the repo root.

## 1. Label a page

```bash
python3 -m parser_eval.new_label data/raw/report.pdf 7 table
```

This writes `labels/report-p007.json` and an image, `pages/report-p007.png`. Fill in the label while
looking at the **image**, not at parser output, or you will copy the parser's mistakes.

- `reading_order`: 3 to 6 short snippets, unique on the page, in the order a person reads them.
  Include both columns. Leave out floating captions, whose position is ambiguous.
- `tables`: every row, header included. Repeat a merged cell's value in each cell it spans.
- `figures`: the facts a description must contain. Each fact lists its accepted wordings.
- `should_flag`: true if the pipeline should reject this page (blank scan, garbled text).
- `verified`: set to true once checked. Unverified labels are not scored. Replace or remove every
  `TODO` first, or the label is rejected.

Aim for 10 multi-column text pages, 18 tables, 10 figures, 2 scans, and a few deliberately broken pages.

## 2. Save parser output

```bash
~/.venvs/rag/bin/python -m parser_eval.predict docling-v2
```

This runs the parser on every labeled page, verified or not. Choices: `pdfplumber`, `docling`, and
`docling-v2` (Docling with its newer table model). To add a parser, add a factory to
`parser_eval/adapters.py`. Each run first deletes that parser's old output, so a failed page scores as empty.
These adapters don't describe figures or flag bad pages yet, so those scores stay at 0.

Each page is saved to `predictions/<parser>/<page_id>.json`:

```json
{
  "page_id": "report-p007",
  "text": "full page text",
  "tables": [{"cells": [["ID", "Name"], ["1", "alpha"]]}],
  "figure_descriptions": ["Bar chart showing ..."],
  "flagged": false,
  "seconds": 1.4
}
```

## 3. Score it

```bash
python3 -m parser_eval.score docling
```

- **Table cells:** right value, right column, right row. Spaces around symbols are ignored,
  so `55.6±2.7` equals `55.6 ± 2.7`. Missing tables score 0, and extra cells in a
  matched table lower the score. A table the parser invents on its own is not penalized.
- **Reading order:** a page passes only if every snippet appears, in order.
- **Figure facts:** whole-word match. It cannot detect false statements, so read some descriptions.
- **Good pages kept:** pages without `should_flag` that produced output and were not flagged.
- A page with no output scores as empty, so a crash never improves a parser's average.
