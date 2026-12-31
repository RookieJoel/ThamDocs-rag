import json
import sys

import pytest

from parser_eval import predict
from parser_eval.adapters import clean_cells
from parser_eval.schema import PageLabel, PagePrediction, Table, load_pages


@pytest.fixture
def workspace(tmp_path):
    """Two labeled pages, one of them unverified, from one PDF."""
    labels = tmp_path / "eval" / "labels"
    labels.mkdir(parents=True)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc.pdf").write_bytes(b"%PDF-")
    for page, verified in ((1, True), (2, False)):
        label = PageLabel(
            page_id=f"doc-p{page:03d}",
            source_file="doc.pdf",
            page=page,
            category="text",
            verified=verified,
            reading_order=["first"],
        )
        (labels / f"{label.page_id}.json").write_text(label.model_dump_json(), encoding="utf-8")
    return tmp_path


def run(monkeypatch, workspace, adapter, *extra):
    monkeypatch.setitem(predict.ADAPTERS, "fake", lambda: adapter)
    dirs = ["--eval-dir", str(workspace / "eval"), "--raw-dir", str(workspace / "raw")]
    monkeypatch.setattr(sys, "argv", ["predict", "fake", *dirs, *extra])
    return predict.main()


def test_clean_cells_replaces_missing_cells_and_keeps_shape():
    assert clean_cells([["a", None], [None, " b\nc "]]) == [["a", ""], ["", "b\nc"]]


def test_writes_one_loadable_timed_prediction_per_label(monkeypatch, workspace):
    def adapter(pdf, page):
        return predict.Extraction(text=f"{pdf.name} {page}", tables=[Table(cells=[["x"]])])

    assert run(monkeypatch, workspace, adapter) == 0
    pages = load_pages(workspace / "eval" / "predictions" / "fake", PagePrediction)
    assert {page_id: p.text for page_id, p in pages.items()} == {"doc-p001": "doc.pdf 1", "doc-p002": "doc.pdf 2"}
    assert all(p.seconds is not None and p.tables for p in pages.values())


def test_failed_page_is_reported_and_its_stale_output_removed(monkeypatch, workspace, capsys):
    stale = workspace / "eval" / "predictions" / "fake" / "doc-p001.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"page_id": "doc-p001", "text": "old run"}), encoding="utf-8")

    def adapter(pdf, page):
        if page == 1:
            raise RuntimeError("parser broke")
        return predict.Extraction(text="ok")

    assert run(monkeypatch, workspace, adapter) == 1
    assert not stale.exists()
    assert (stale.parent / "doc-p002.json").exists()
    assert "doc-p001: RuntimeError: parser broke" in capsys.readouterr().err


def test_missing_pdf_fails_that_page(monkeypatch, workspace, capsys):
    (workspace / "raw" / "doc.pdf").unlink()
    assert run(monkeypatch, workspace, lambda pdf, page: predict.Extraction()) == 1
    assert "doc.pdf" in capsys.readouterr().err


def test_no_labels_is_an_error(monkeypatch, workspace):
    for path in (workspace / "eval" / "labels").glob("*.json"):
        path.unlink()
    assert run(monkeypatch, workspace, lambda pdf, page: predict.Extraction()) == 1


def test_failed_parser_load_leaves_no_old_predictions(monkeypatch, workspace):
    stale = workspace / "eval" / "predictions" / "fake" / "doc-p001.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")

    def broken_factory():
        raise RuntimeError("model download failed")

    dirs = ["--eval-dir", str(workspace / "eval"), "--raw-dir", str(workspace / "raw")]
    monkeypatch.setitem(predict.ADAPTERS, "fake", broken_factory)
    monkeypatch.setattr(sys, "argv", ["predict", "fake", *dirs])
    with pytest.raises(RuntimeError, match="model download failed"):
        predict.main()
    assert not stale.exists()
