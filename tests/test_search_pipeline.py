"""The search and embedding commands on a real SQLite file, with small stand-ins for the models."""

import json
from contextlib import closing

import numpy as np
import pytest

from chunking_pipeline.models import Chunk, Part
from chunking_pipeline.store import ChunkStore
from data_ingestion_pipeline.models import ElementKind, PageCheck, ParsedDocument
from data_ingestion_pipeline.store import Store
from search_pipeline import embedding, searching
from search_pipeline.embed import load_encoder
from search_pipeline.rerank import load_reranker

SETTINGS = "400w-50o"


def encode(items):
    return np.ones((len(items), 2), np.float32)


@pytest.fixture
def store_dir(tmp_path, monkeypatch):
    """Twenty chunks that match "zebra" less and less, and one that is only a reference."""
    with closing(Store(tmp_path)) as documents:
        documents.save("doc", "a.pdf", "1", ParsedDocument(3, ()), [PageCheck(n) for n in (1, 2, 3)])
    bodies = [f"{'zebra ' * (30 - i)}{i}" for i in range(20)]
    chunks = [
        Chunk(f"c{i:02}", "doc", SETTINGS, ElementKind.TEXT, Part.MAIN, "T", "S", 2, 3, i, i, body)
        for i, body in enumerate(bodies)
    ]
    reference = Chunk("ref", "doc", SETTINGS, ElementKind.TEXT, Part.REFERENCES, "T", "S", 3, 3, 99, 99, "zebra 99")
    with closing(ChunkStore(tmp_path)) as store:
        store.save("doc", SETTINGS, [*chunks, reference])
    monkeypatch.setattr(embedding, "load_encoder", lambda *_: encode)
    monkeypatch.setattr(searching, "load_encoder", lambda *_: encode)
    return tmp_path


@pytest.fixture
def asked(monkeypatch):
    """A reranker that likes high numbers, which the first step puts last."""
    calls = []

    def score(question, items):
        calls.append((question, items))
        return [float(text.split()[-1]) for text, _ in items]

    monkeypatch.setattr(searching, "load_reranker", lambda *_: score)
    return calls


def test_search_returns_the_rerankers_best_five_of_fifteen(store_dir, asked, capsys):
    embedding.main(["--store-dir", str(store_dir)])
    capsys.readouterr()
    assert searching.main([" zebra? ", "--json", "--store-dir", str(store_dir)]) == 0
    found = json.loads(capsys.readouterr().out)
    assert [row["chunk_id"] for row in found] == ["c14", "c13", "c12", "c11", "c10"]
    assert (found[0]["score"], found[0]["source_file"], found[0]["page_start"], found[0]["page_end"]) == (14, "a.pdf", 2, 3)
    [(question, items)] = asked
    assert (question, len(items)) == ("zebra?", 15)
    assert items[0][0].startswith("T\nS\n\nzebra")


def test_both_searches_bring_candidates_and_the_reranker_gets_the_picture():
    """Only keyword search can find the first chunk, and only meaning search the last, a figure."""
    filler = [searching.SearchableChunk(f"f{i}", "a.pdf", "text", 1, 1, "T", "S", "filler") for i in range(30)]
    keyword = searching.SearchableChunk("keyword", "a.pdf", "text", 1, 1, "T", "S", "zebra")
    meaning = searching.SearchableChunk("meaning", "a.pdf", "figure", 1, 1, "T", "S", "Figure 1", "assets/f.png")
    vectors = np.array([[-1, 0], *([[0, 1]] * 30), [1, 0]], np.float32)
    asked = []

    def score(question, items):
        asked.extend(items)
        return [float("filler" not in text) for text, _ in items]

    chunks = [keyword, *filler, meaning]
    results = searching.find_best("zebra", np.array([1, 0], np.float32), chunks, vectors, score)
    assert {result.chunk.chunk_id for result in results[:2]} == {"keyword", "meaning"}
    assert ("T\nS\n\nFigure 1", "assets/f.png") in asked


def test_missing_model_folder_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="no embedding model in"):
        load_encoder(tmp_path / "gone", tmp_path)
    with pytest.raises(FileNotFoundError, match="no reranker in"):
        load_reranker(tmp_path / "gone", tmp_path)


def test_plain_output_shows_file_pages_and_shortened_text(store_dir, asked, capsys):
    embedding.main(["--store-dir", str(store_dir)])
    capsys.readouterr()
    searching.main(["zebra", "--store-dir", str(store_dir)])
    out = capsys.readouterr().out
    assert out.startswith("1. a.pdf p2-3, text, score 14.00\n   S\n   zebra")
    assert out.count("a.pdf") == 5


def test_picture_path_is_shown_for_a_figure():
    chunk = searching.SearchableChunk("f", "a.pdf", "figure", 4, 4, "T", "", "Figure 1: Up", "assets/f.png")
    assert searching.describe(2, searching.Result(chunk, 0.5)) == (
        "2. a.pdf p4, figure, score 0.50\n   T\n   Figure 1: Up\n   picture: assets/f.png"
    )


@pytest.mark.parametrize(("args", "message"), [
    (["  "], "question is empty"),
    (["zebra", "--settings", "nope"], "no chunks for nope"),
    (["zebra"], "20 chunks have no vector, run search_pipeline/embedding.py"),
    (["zebra", "--store-dir", "/nowhere"], "no ingestion.db"),
])
def test_bad_input_stops_before_loading_a_model(store_dir, monkeypatch, capsys, args, message):
    monkeypatch.setattr(searching, "load_encoder", lambda *_: pytest.fail("a model was loaded"))
    with pytest.raises(SystemExit):
        searching.main(["--store-dir", str(store_dir), *args])
    assert message in capsys.readouterr().err


def test_embedding_twice_does_nothing_new(store_dir, capsys):
    embedding.main(["--store-dir", str(store_dir)])
    embedding.main(["--store-dir", str(store_dir)])
    assert capsys.readouterr().out == "filled in 21 vectors\nfilled in 0 vectors\n"
