"""Create an empty label for one PDF page, plus an image of the page to label from.

Usage: python3 -m parser_eval.new_label data/raw/report.pdf 7 table
Needs pdftoppm (brew install poppler).
"""

import argparse
import subprocess
import sys
from pathlib import Path

from parser_eval.schema import PLACEHOLDER, Category, FigureLabel, PageLabel, Table
from parser_eval.score import EVAL_DIR

IMAGE_DPI = 150


def blank_label(pdf: Path, page: int, category: Category) -> PageLabel:
    return PageLabel(
        page_id=f"{pdf.stem}-p{page:03d}",
        source_file=pdf.name,
        page=page,
        category=category,
        reading_order=[f"{PLACEHOLDER} first snippet", f"{PLACEHOLDER} second snippet"],
        tables=[Table(caption="", cells=[[f"{PLACEHOLDER} header"], [f"{PLACEHOLDER} value"]])]
        if category is Category.TABLE
        else [],
        figures=[FigureLabel(caption="", key_facts=[[f"{PLACEHOLDER} fact", f"{PLACEHOLDER} same fact, other wording"]])]
        if category is Category.FIGURE
        else [],
    )


def render_page(pdf: Path, page: int, image: Path) -> None:
    image.parent.mkdir(parents=True, exist_ok=True)
    command = ["pdftoppm", "-r", str(IMAGE_DPI), "-f", str(page), "-l", str(page), "-png", "-singlefile"]
    subprocess.run([*command, str(pdf), str(image.with_suffix(""))], check=True, capture_output=True, text=True)
    if not image.exists():
        raise ValueError(f"pdftoppm wrote no image; does {pdf} have a page {page}?")


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("page", type=int, help="page number, starting at 1")
    cli.add_argument("category", type=Category, choices=list(Category), metavar="text|table|figure|scan")
    cli.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    args = cli.parse_args()

    if not args.pdf.is_file() or args.page < 1:
        print("error: need an existing PDF and a page number of 1 or more", file=sys.stderr)
        return 1
    label = blank_label(args.pdf, args.page, args.category)
    label_path = args.eval_dir / "labels" / f"{label.page_id}.json"
    image_path = args.eval_dir / "pages" / f"{label.page_id}.png"
    try:
        render_page(args.pdf, args.page, image_path)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with label_path.open("x", encoding="utf-8") as file:  # "x" never overwrites a label
            file.write(label.model_dump_json(indent=2) + "\n")
    except FileExistsError:
        print(f"error: {label_path} already exists", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print("error: pdftoppm not found; run: brew install poppler", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print(f"error: pdftoppm failed: {error.stderr.strip()}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Label: {label_path}\nImage: {image_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
