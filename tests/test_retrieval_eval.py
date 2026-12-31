"""Ranking and scoring with tiny hand-made vectors. No model is loaded."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from chunking_pipeline.models import Chunk, Part
from chunking_pipeline.store import ChunkStore
from data_ingestion_pipeline.models import ElementKind, PageCheck, ParsedDocument
from data_ingestion_pipeline.store import Store
from retrieval_eval import evaluate
from retrieval_eval.saved_scores import SavedScores
from retrieval_eval.score import Source, first_hit, is_answer, sources_found, summarize
from search_pipeline.embed import embed_missing, embedding_input
from search_pipeline.rank import SearchableChunk, fuse, load_vectors, rank_by_keyword, rank_by_meaning, searchable_chunks
from search_pipeline.rerank import rerank


def searchable(body="text", kind="text", pages=(1, 1), source="a.pdf"):
    return SearchableChunk("id", source, kind, pages[0], pages[1], "Title", "1 Intro", body)


def test_keyword_ranking_prefers_matching_words_and_leaves_out_the_rest():
    found = [searchable("cats sleep"), searchable("dogs bark loudly"), searchable("a dog and a cat")]
    assert rank_by_keyword(found, 'Do "dogs" bark?')[0] == 1
    assert rank_by_keyword(found, "zebra") == []
    assert rank_by_keyword(found, "?!") == []


def test_keyword_search_sees_the_section_path():
    assert rank_by_keyword([searchable("x"), searchable("y")], "intro") == [0, 1]


def test_meaning_ranking_is_by_cosine():
    vectors = np.array([[1, 0], [0, 5], [3, 3]], dtype=np.float32)
    assert rank_by_meaning(vectors, np.array([0, 1], dtype=np.float32)) == [1, 2, 0]


def test_fusion_rewards_agreement():
    assert fuse([[0, 1, 2], [2, 1]])[0] == 2
    assert set(fuse([[0, 1, 2], [2, 1]])) == {0, 1, 2}


@pytest.mark.parametrize(("chunk", "expected"), [
    (searchable("it was  the\nbest score here", pages=(2, 4)), True),
    (searchable("it was the best"), False),
    (searchable("the best score", pages=(5, 6)), False),
    (searchable("the best score", pages=(3, 3), source="b.pdf"), False),
    (searchable("the best score", pages=(3, 3), kind="table"), False),
])
def test_text_answer_needs_file_page_and_quote(chunk, expected):
    assert is_answer(chunk, Source("a.pdf", 3, "text", "the best score")) is expected


def test_caption_must_match_the_whole_number():
    table = Source("a.pdf", 1, "table", "Table 1")
    assert is_answer(searchable("Table 1: Scores", kind="table"), table)
    assert not is_answer(searchable("Table 12: Scores", kind="table"), table)


def test_scores():
    sources = [Source("a.pdf", 1, "text", "alpha"), Source("a.pdf", 1, "text", "beta")]
    ranked = [searchable("none"), searchable("alpha"), searchable("beta")]
    assert first_hit(ranked, sources) == 2
    assert sources_found(ranked[:2], sources) == 0.5
    assert first_hit(ranked[:1], sources) is None
    assert summarize([1, 5, 6, None]) == (2, pytest.approx((1 + 1 / 5 + 1 / 6) / 4))


def chunk(chunk_id, settings, part=Part.MAIN, body="Same."):
    return Chunk(chunk_id, "doc", settings, ElementKind.TEXT, part, "T", "S", 1, 1, 0, 0, body)


@pytest.fixture
def store(tmp_path):
    with closing(Store(tmp_path)) as documents:
        documents.save("doc", "a.pdf", "1", ParsedDocument(1, ()), [PageCheck(1)])
    with closing(ChunkStore(tmp_path)) as chunks:
        chunks.save("doc", "one", [chunk("a", "one"), chunk("b", "one", Part.REFERENCES, "Refs.")])
        chunks.save("doc", "two", [chunk("c", "two")])
        yield chunks


def vectors(store):
    query = "SELECT chunk_id, vector FROM embeddings ORDER BY chunk_id"
    return {chunk_id: np.frombuffer(vector, np.float32).tolist() for chunk_id, vector in store.db.execute(query)}


def test_copied_vector_equals_the_original_and_is_stored_as_float32(store):
    embed_missing(store.db, "r", lambda items: np.array([[len(text)] for text, _ in items], np.float16))
    store.save("doc", "three", [chunk("d", "three")])
    embed_missing(store.db, "r", lambda items: pytest.fail("nothing new to embed"))
    assert vectors(store) == {"a": [10], "b": [10], "c": [10], "d": [10]}


def test_picture_is_part_of_the_input(store):
    figure = replace(chunk("f", "three"), kind=ElementKind.FIGURE, image_path="f.png")
    store.save("doc", "three", [figure])
    embed_missing(store.db, "r", lambda items: np.array([[1 if image else 0] for _, image in items], np.float32))
    assert vectors(store) == {"a": [0], "b": [0], "c": [0], "f": [1]}


def test_stopped_run_keeps_finished_batches(store):
    store.save("doc", "three", [chunk(f"x{i}", "three", body=f"Text {i}") for i in range(6)])
    batches = []

    def encode(items):
        batches.append(items)
        if len(batches) == 2:
            raise RuntimeError("stopped")
        return np.ones((len(items), 1), np.float32)

    with pytest.raises(RuntimeError):
        embed_missing(store.db, "r", encode)
    assert len(vectors(store)) >= len(batches[0])


def test_search_leaves_out_references(store):
    assert [c.chunk_id for c in searchable_chunks(store.db, "one")] == ["a"]


def test_vectors_come_back_in_chunk_order(store):
    found = [replace(searchable(), chunk_id=chunk_id) for chunk_id in ("c", "a")]
    for chunk_id, value in (("a", 1), ("c", 3)):
        store.db.execute("INSERT INTO embeddings VALUES (?, 'r', ?)", (chunk_id, np.float32([value]).tobytes()))
    assert load_vectors(store.db, found, "r").tolist() == [[3], [1]]


def test_command_scores_only_the_top_five(tmp_path, monkeypatch, capsys):
    with closing(Store(tmp_path)) as documents:
        documents.save("doc", "a.pdf", "1", ParsedDocument(1, ()), [PageCheck(1)])
    with closing(ChunkStore(tmp_path)) as chunks:
        bodies = ["zebra"] + ["filler"] * 6
        chunks.save("doc", "one", [chunk(str(i), "one", body=f"{body} {i}") for i, body in enumerate(bodies)])

    def encode(items):  # the answer, chunk 0, is the least similar to the question
        return np.array([[1, 0] if text == "zebra?" else [int(text[-1]) - 9, 9] for text, _ in items], np.float32)

    monkeypatch.setattr(evaluate, "load_encoder", lambda *_: encode)
    question = {"id": "q", "type": "text", "question": "zebra?", "found_in": [
        {"source_file": "a.pdf", "page": 1, "kind": "text", "quote": "zebra 0"}]}
    (tmp_path / "q.json").write_text(json.dumps([question]))
    output = tmp_path / "out.json"
    args = ["one", "--store-dir", str(tmp_path), "--questions", str(tmp_path / "q.json"), "--output", str(output)]
    assert evaluate.main(args) == 0
    results = {row["search"]: row for row in json.loads(output.read_text())}
    assert (results["keyword"]["rank"], results["keyword"]["sources_found"]) == (1, 1)
    assert (results["meaning"]["rank"], results["meaning"]["sources_found"], results["meaning"]["words"]) == (7, 0, 10)


def test_reranking_sorts_the_candidates_and_keeps_the_rest_in_place():
    assert rerank([5, 3, 8, 1], {5: 0.1, 3: 0.9, 8: 0.5}, top=3) == [3, 8, 5, 1]
    assert rerank([5, 3], {5: 0.5, 3: 0.5}, top=3) == [5, 3]
    assert rerank([], {}, top=3) == []


def test_scores_are_saved_so_a_stopped_run_goes_on(tmp_path):
    asked = []

    def score(question, items):
        asked.extend(items)
        if question == "crash":
            raise OSError("drive gone")
        return [len(text) for text, _ in items]

    saved = SavedScores(score, tmp_path / "scores.json", "model")
    assert saved("q", [("a", None), ("bb", "x.png")]) == [1, 2]
    with pytest.raises(OSError):
        saved("crash", [("a", None)])
    again = SavedScores(score, tmp_path / "scores.json", "model")
    asked.clear()
    assert again("q", [("bb", None), ("bb", "x.png"), ("a", None)]) == [2, 2, 1]
    assert asked == [("bb", None)]  # the same text without the picture is a different input
    assert again.chunks_read == 1
    assert SavedScores(score, tmp_path / "scores.json", "other")("q", [("a", None)]) == [1]
    assert len(asked) == 2


def test_command_reranks_both_first_steps(tmp_path, monkeypatch):
    with closing(Store(tmp_path)) as documents:
        documents.save("doc", "a.pdf", "1", ParsedDocument(1, ()), [PageCheck(1)])
    with closing(ChunkStore(tmp_path)) as chunks:
        chunks.save("doc", "one", [chunk(str(i), "one", body=f"{'zebra ' * (9 - i)}{i}") for i in range(9)])
    asked = []

    def score(question, items):  # likes the chunk that keyword search likes least
        asked.append((question, len(items)))
        return [float(text[-1]) for text, _ in items]

    monkeypatch.setattr(evaluate, "load_encoder", lambda *_: lambda items: np.ones((len(items), 2), np.float32))
    monkeypatch.setattr(evaluate, "load_reranker", lambda *_: score)
    question = {"id": "q", "type": "text", "question": "zebra?", "found_in": [
        {"source_file": "a.pdf", "page": 1, "kind": "text", "quote": "zebra 8"}]}
    (tmp_path / "q.json").write_text(json.dumps([question]))
    output = tmp_path / "out.json"
    args = ["one", "--rerank", "--store-dir", str(tmp_path), "--questions", str(tmp_path / "q.json")]
    assert evaluate.main([*args, "--output", str(output)]) == 0
    ranks = {row["search"]: row["rank"] for row in json.loads(output.read_text())}
    assert ranks["keyword"] > 1
    assert ranks["keyword+rerank"] == ranks["both+rerank"] == 1
    assert asked == [("zebra?", 9)]  # each chunk is read once, even when both first steps find it


def test_embedding_puts_title_and_section_on_top():
    assert embedding_input("T", "S > U", "Body") == "T\nS > U\n\nBody"
    assert embedding_input("T", "T", "Body") == "T\n\nBody"


def test_same_input_is_embedded_once_and_finished_work_is_kept(store):
    calls = []

    def encode(items):
        calls.extend(items)
        return np.ones((len(items), 2), dtype=np.float32)

    assert embed_missing(store.db, "r", encode) == 3
    assert sorted(calls) == [("T\nS\n\nRefs.", None), ("T\nS\n\nSame.", None)]
    assert embed_missing(store.db, "r", encode) == 0
    store.save("doc", "three", [chunk("d", "three")])
    assert embed_missing(store.db, "r", encode) == 1
    assert len(calls) == 2  # the same text already has a vector under other settings
    with pytest.raises(sqlite3.IntegrityError):
        store.db.execute("INSERT INTO embeddings VALUES ('missing', 'r', x'00')")
