"""The whole pipeline with a fake parser and a real store on disk."""

import itertools
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from data_ingestion_pipeline import ingestion
from data_ingestion_pipeline.models import Element, ElementKind, ParsedDocument
from data_ingestion_pipeline.store import Store

REPO = Path(__file__).resolve().parent.parent


def fake_parse(pdf: Path) -> ParsedDocument:
    """Page 1 is good, page 2 has a badly read table, page 3 is empty. The word "broken" can't be parsed."""
    body = pdf.read_text()
    if "broken" in body:
        raise RuntimeError("cannot parse")
    return ParsedDocument(
        page_count=3,
        elements=(
            Element(0, 1, ElementKind.TEXT, "Intro", f"text of {body}"),
            Element(1, 1, ElementKind.FIGURE, "Intro", "Figure 1", image=f"png of {body}".encode()),
            Element(2, 1, ElementKind.TABLE, "Intro", "Table 1", cells=(("ä", "1"),)),
            Element(3, 2, ElementKind.TABLE, "Results", "Table 2", cells=(("1.5 2.5",),)),
        ),
    )


def parser_must_not_load():
    raise AssertionError("the parser was loaded with nothing to parse")


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    (folder / "a.pdf").write_text("alpha")
    (folder / "b.pdf").write_text("beta")
    return folder


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path / "store"


def ingest(raw, store_dir, load_parser=lambda: fake_parse):
    with closing(Store(store_dir)) as store:
        return dict(ingestion.ingest(raw, store, load_parser))


def query(store_dir, sql):
    with closing(sqlite3.connect(store_dir / "ingestion.db")) as db:
        return db.execute(sql).fetchall()


def snapshot(store_dir):
    """Everything a later stage can see: the rows, and the images on disk."""
    tables = ("documents", "pages", "elements", "ready_elements")
    files = (path for path in (store_dir / "assets").rglob("*") if path.is_file() and not path.name.startswith("._"))
    return (
        [query(store_dir, f"SELECT * FROM {table} ORDER BY 1, 2, 3") for table in tables],
        {path.relative_to(store_dir).as_posix(): path.read_bytes() for path in files},
    )


def ready_images(store_dir):
    paths = query(store_dir, "SELECT image_path FROM ready_elements WHERE image_path IS NOT NULL")
    return sorted((store_dir / path).read_bytes() for (path,) in paths)


def test_stores_every_page_but_only_ok_pages_are_ready(raw, store_dir):
    assert ingest(raw, store_dir) == {"stored": 2, "skipped": 0, "failed": 0}
    statuses = "SELECT page_no, pages.status FROM pages JOIN documents USING (doc_id) WHERE source_name = 'a.pdf'"
    assert query(store_dir, statuses) == [(1, "ok"), (2, "quarantined"), (3, "quarantined")]
    ready = query(
        store_dir,
        "SELECT position, page_no, kind, section, content, cells FROM ready_elements "
        "WHERE source_name = 'a.pdf' ORDER BY position",
    )
    assert ready == [
        (0, 1, "text", "Intro", "text of alpha", None),
        (1, 1, "figure", "Intro", "Figure 1", None),
        (2, 1, "table", "Intro", "Table 1", '[["ä", "1"]]'),
    ]
    assert query(store_dir, "SELECT count(*) FROM elements") == [(8,)]
    assert ready_images(store_dir) == [b"png of alpha", b"png of beta"]


def test_second_run_changes_nothing_and_does_not_load_the_parser(raw, store_dir):
    ingest(raw, store_dir)
    before = snapshot(store_dir)
    assert ingest(raw, store_dir, parser_must_not_load) == {"stored": 0, "skipped": 2, "failed": 0}
    assert snapshot(store_dir) == before


def test_same_content_under_another_name_is_stored_once(raw, store_dir):
    shutil.copy(raw / "a.pdf", raw / "a copy.pdf")
    assert ingest(raw, store_dir) == {"stored": 2, "skipped": 1, "failed": 0}
    shutil.copy(raw / "b.pdf", raw / "later copy.PDF")
    assert ingest(raw, store_dir, parser_must_not_load) == {"stored": 0, "skipped": 4, "failed": 0}
    assert query(store_dir, "SELECT count(*) FROM documents") == [(2,)]


def test_macos_companion_files_are_ignored(raw, store_dir):
    (raw / "._a.pdf").write_text("finder metadata")
    assert ingest(raw, store_dir)["stored"] == 2


def test_failed_file_is_recorded_and_retried_without_stopping_the_others(raw, store_dir):
    (raw / "a.pdf").write_text("broken")
    (raw / "missing.pdf").symlink_to(raw / "nowhere.pdf")
    assert ingest(raw, store_dir) == {"stored": 1, "skipped": 0, "failed": 2}
    failed = "SELECT source_name, status, error FROM documents WHERE status = 'failed'"
    assert query(store_dir, failed) == [("a.pdf", "failed", "RuntimeError: cannot parse")]

    def fixed_parse(pdf):
        return ParsedDocument(1, (Element(0, 1, ElementKind.TEXT, "", "now readable"),))

    assert ingest(raw, store_dir, lambda: fixed_parse) == {"stored": 1, "skipped": 1, "failed": 1}
    assert query(store_dir, failed) == []
    assert query(store_dir, "SELECT error FROM documents") == [(None,), (None,)]
    assert ("now readable",) in query(store_dir, "SELECT content FROM ready_elements")


def test_new_pipeline_version_replaces_the_old_output(raw, store_dir, monkeypatch):
    ingest(raw, store_dir)
    monkeypatch.setattr(ingestion, "PIPELINE_VERSION", "next")

    def next_parse(pdf):
        return ParsedDocument(1, (Element(0, 1, ElementKind.FIGURE, "", "new", image=b"new png"),))

    assert ingest(raw, store_dir, lambda: next_parse) == {"stored": 2, "skipped": 0, "failed": 0}
    rows, images = snapshot(store_dir)
    assert [len(table) for table in rows] == [2, 2, 2, 2]
    assert list(images.values()) == [b"new png"] * 2
    assert ready_images(store_dir) == [b"new png"] * 2


def test_failed_reprocessing_keeps_the_older_version_and_is_retried(raw, store_dir, monkeypatch):
    ingest(raw, store_dir)
    before = query(store_dir, "SELECT * FROM ready_elements")
    monkeypatch.setattr(ingestion, "PIPELINE_VERSION", "next")

    def failing_parse(pdf):
        raise RuntimeError("new version is buggy")

    for _attempt in range(2):
        assert ingest(raw, store_dir, lambda: failing_parse) == {"stored": 0, "skipped": 0, "failed": 2}
    assert query(store_dir, "SELECT * FROM ready_elements") == before
    assert ready_images(store_dir) == [b"png of alpha", b"png of beta"]
    errors = query(store_dir, "SELECT status, error FROM documents")
    assert errors == [("stored", "RuntimeError: new version is buggy")] * 2


STEPS_A_CRASH_CAN_HIT = {"open", "os.mkdir", "os.rename", "os.remove", "os.rmdir"}


def ingest_in_a_process_that_dies_at_step(step, raw, store_dir) -> bool:
    """Run for real in a child process and kill it just before its nth SQL statement or file change."""
    pid = os.fork()
    if pid == 0:
        try:
            steps = itertools.count(1)

            def die_when_due(*_args):
                if next(steps) == step:
                    os._exit(1)

            store = Store(store_dir)
            store.db.set_trace_callback(die_when_due)
            sys.addaudithook(lambda event, _args: die_when_due() if event in STEPS_A_CRASH_CAN_HIT else None)
            ingestion.ingest(raw, store, lambda: fake_parse)
            os._exit(0)
        finally:
            os._exit(2)
    exit_code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    assert exit_code in (0, 1), "the child failed instead of dying where it was told to"
    return exit_code == 1


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")  # the child uses no other threads
@pytest.mark.parametrize("already_stored", [False, True], ids=["first run", "new pipeline version"])
def test_a_crash_at_any_point_is_repaired_by_the_next_run(raw, store_dir, tmp_path, monkeypatch, already_stored):
    monkeypatch.setattr("data_ingestion_pipeline.store.now", lambda: "a fixed time")
    if already_stored:
        ingest(raw, store_dir)
        monkeypatch.setattr(ingestion, "PIPELINE_VERSION", "next")
    else:
        Store(store_dir).close()
    clean_dir = tmp_path / "clean"
    shutil.copytree(store_dir, clean_dir)
    ingest(raw, clean_dir)
    expected = snapshot(clean_dir)

    left_images_behind = False
    for step in itertools.count(1):
        crashed_dir = tmp_path / f"crash-{step}"
        shutil.copytree(store_dir, crashed_dir)
        if not ingest_in_a_process_that_dies_at_step(step, raw, crashed_dir):
            break
        in_use = ready_images(crashed_dir)  # fails if a stored row points to a missing image
        left_images_behind |= len(snapshot(crashed_dir)[1]) > len(in_use)
        ingest(raw, crashed_dir)
        assert snapshot(crashed_dir) == expected, f"crash at step {step}"
    assert left_images_behind


def run_main(monkeypatch, raw, store_dir):
    monkeypatch.setattr(ingestion, "load_docling", lambda: fake_parse)
    return ingestion.main(["--raw-dir", str(raw), "--store-dir", str(store_dir)])


def test_main_reports_counts_and_quarantined_pages(raw, store_dir, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        assert run_main(monkeypatch, raw, store_dir) == 0
    assert "2 stored, 0 skipped, 0 failed" in caplog.text
    assert "a.pdf p2: packed cells" in caplog.text
    assert "a.pdf p3: no content" in caplog.text


def test_main_exits_1_if_any_file_failed(raw, store_dir, monkeypatch):
    (raw / "a.pdf").write_text("broken")
    assert run_main(monkeypatch, raw, store_dir) == 1


@pytest.mark.parametrize(
    "command", [["data_ingestion_pipeline/ingestion.py"], ["-m", "data_ingestion_pipeline.ingestion"]]
)
def test_runs_as_a_script_and_as_a_module(command, tmp_path, store_dir):
    empty = tmp_path / "empty"
    empty.mkdir()
    args = [sys.executable, *command, "--raw-dir", str(empty), "--store-dir", str(store_dir)]
    done = subprocess.run(args, cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "0 stored, 0 skipped, 0 failed" in done.stderr
    missing = subprocess.run([*args[:-4], "--raw-dir", str(tmp_path / "typo")], cwd=REPO, capture_output=True)
    assert missing.returncode == 2
