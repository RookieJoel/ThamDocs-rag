"""Chunking from labelled elements to saved rows, with a real SQLite file."""

import json
import sqlite3
from contextlib import closing

import pytest

from chunking_pipeline.chunker import chunk_document
from chunking_pipeline.models import Part, SourceElement
from chunking_pipeline.sections import join_broken, label_sections
from chunking_pipeline.split import make_splitter, word_count
from chunking_pipeline.store import ChunkStore
from data_ingestion_pipeline.models import Element, ElementKind, PageCheck, ParsedDocument
from data_ingestion_pipeline.store import Store

TEXT, TABLE, FIGURE = ElementKind.TEXT, ElementKind.TABLE, ElementKind.FIGURE
EIGHT = "one two three four five six seven eight"


def el(position, content, section="1 Intro", kind=TEXT, page=1, **extra):
    return SourceElement(position, page, kind, section, content, **extra)


def sentences(count, words=10):
    return " ".join(f"S{i} " + "word " * (words - 2) + "end." for i in range(count))


def chunks(elements, max_words=400, overlap=50, size=(500, 500)):
    return chunk_document("doc", elements, make_splitter(max_words, overlap), "test", lambda _: size)


# --- splitting ---


def test_text_under_the_limit_stays_whole():
    text = sentences(3) + "\n\n" + sentences(3)
    assert make_splitter(400, 50)(text) == [(0, len(text))]


@pytest.mark.parametrize("text", [
    sentences(100),
    "\n\n".join(sentences(12) for _ in range(9)),
    "word " * 1000 + "end",
    "same line.\n\n" * 200,
])
def test_chunks_respect_the_limit_and_lose_no_words(text):
    spans = make_splitter(100, 20)(text)
    assert len(spans) > 1
    assert all(0 < word_count(text[start:end]) <= 100 for start, end in spans)
    for (start, end), (next_start, next_end) in zip(spans, spans[1:], strict=False):
        assert start < next_start and end < next_end
        assert not text[end:next_start].strip()
    assert not text[: spans[0][0]].strip() and not text[spans[-1][1] :].strip()


def test_cuts_between_paragraphs_when_it_can():
    paragraphs = [sentences(6) for _ in range(4)]
    text = "\n\n".join(paragraphs)
    assert [text[a:b] for a, b in make_splitter(100, 0)(text)] == paragraphs


@pytest.mark.parametrize("text", [
    sentences(20),  # cut between sentences
    "\n\n".join(sentences(8) for _ in range(3)),  # cut between paragraphs that are longer than the overlap
])
def test_next_chunk_repeats_the_last_whole_sentences(text):
    spans = make_splitter(100, 20)(text)
    assert len(spans) > 1
    for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
        assert word_count(text[start:end]) == 20
        assert text[start] == "S"


def test_no_overlap_when_the_last_sentence_is_too_long():
    text = "\n\n".join(sentences(1, words=60) for _ in range(3))
    assert [text[a:b] for a, b in make_splitter(100, 20)(text)] == text.split("\n\n")


def test_chunks_have_no_whitespace_around_them():
    for text, size, overlap in [("a b c\n\n  d", 3, 0), ("a.\n\n  B c.\n\n  D e f.", 4, 2), ("  a b  É ", 2, 1), (" a ", 9, 0)]:
        parts = [text[a:b] for a, b in make_splitter(size, overlap)(text)]
        assert parts == [part.strip() for part in parts]


def test_a_full_chunk_is_not_cut():
    assert len(make_splitter(100, 20)(sentences(10))) == 1


def test_overlap_can_start_at_a_paragraph_that_follows_no_sentence_end():
    text = "word " * 78 + "\n\nshort list item\n\n" + sentences(8)
    spans = make_splitter(100, 15)(text)
    assert text[spans[1][0] :].startswith("short list item")


def test_bad_sizes_are_refused():
    with pytest.raises(ValueError):
        make_splitter(50, 50)
    with pytest.raises(ValueError):
        make_splitter(50, -1)


# --- sections ---


def test_heading_path_comes_from_section_numbers():
    names = ["Title", "2 Method", "2.1 Setup", "User", "3 Results", "References", "A Extra", "A.1 More"]
    labelled = label_sections([el(i, "x", name) for i, name in enumerate(names)])
    assert [item.path for item in labelled] == [
        "Title", "2 Method", "2 Method > 2.1 Setup", "2 Method > 2.1 Setup > User", "3 Results",
        "References", "A Extra", "A Extra > A.1 More",
    ]
    assert [item.part for item in labelled] == [Part.MAIN] * 5 + [Part.REFERENCES] + [Part.APPENDIX] * 2


def joined(first, second, part=Part.MAIN, positions=(0, 1), known=frozenset({0, 1, 2})):
    return len(join_broken([el(positions[0], first), el(positions[1], second)], part, known)) == 1


def test_joins_a_paragraph_broken_mid_sentence():
    assert joined(EIGHT, EIGHT)


@pytest.mark.parametrize("case", [
    {"first": EIGHT + "."},
    {"second": "One " + EIGHT},
    {"first": "too short"},
    {"second": "too short"},
    {"first": "Figure 1: " + EIGHT},
    {"part": Part.APPENDIX},
    {"positions": (0, 2), "known": frozenset({0, 2})},
])
def test_does_not_join(case):
    assert not joined(**{"first": EIGHT, "second": EIGHT, **case})


# --- whole documents ---


def test_sections_never_share_a_chunk_and_bare_headings_make_none():
    result = chunks([el(0, "1 Intro"), el(1, "Hello."), el(2, "2 Empty", "2 Empty"), el(3, "Bye.", "3 End")])
    assert [(c.section_path, c.body, c.title) for c in result] == [
        ("1 Intro", "Hello.", "1 Intro"), ("3 End", "Bye.", "1 Intro")]


def test_chunk_knows_its_pages_and_positions():
    result = chunks([el(i, sentences(6), page=i + 1) for i in range(4)], max_words=130, overlap=0)
    assert [(c.page_start, c.page_end, c.first_position, c.last_position) for c in result] == [
        (1, 2, 0, 1), (3, 4, 2, 3)]


def test_table_is_one_chunk_with_caption_and_grid():
    (chunk,) = chunks([el(0, "Table 1: Scores", kind=TABLE, cells=(("Model", "Hit"), ("A|B", "90\n%")))])
    assert chunk.kind == TABLE
    assert chunk.body == "Table 1: Scores\n\n| Model | Hit |\n| --- | --- |\n| A\\|B | 90 % |"


def test_figure_keeps_caption_and_picture_but_icons_are_skipped():
    figure = el(0, "Figure 1: Flow", kind=FIGURE, image_path="a.png")
    (chunk,) = chunks([figure])
    assert (chunk.body, chunk.image_path) == ("Figure 1: Flow", "a.png")
    assert len(chunks([figure], size=(99, 500))) == 1  # a caption proves it is a figure
    assert chunks([el(0, "", kind=FIGURE, image_path="a.png")], size=(99, 500)) == []


def test_loose_caption_moves_to_its_figure():
    result = chunks([el(0, "", kind=FIGURE, image_path="a.png"), el(1, "Figure 2: Loop"), el(2, "Text.")])
    assert [(c.kind, c.body) for c in result] == [(TEXT, "Text."), (FIGURE, "Figure 2: Loop")]


def test_ambiguous_loose_captions_stay_in_the_text():
    result = chunks([
        el(0, "", kind=FIGURE, image_path="a.png"), el(1, "Figure 2: Loop"), el(2, "Figure 3: Tree")])
    assert [(c.kind, c.body) for c in result] == [(TEXT, "Figure 2: Loop\n\nFigure 3: Tree"), (FIGURE, "")]


def test_loose_caption_must_be_on_the_same_page_and_serve_one_figure():
    figure, caption = el(0, "", kind=FIGURE, image_path="a.png"), el(1, "Figure 2: Loop", page=2)
    assert chunks([figure, caption])[-1].body == ""
    second = el(2, "", kind=FIGURE, image_path="b.png")
    shared = chunks([figure, el(1, "Figure 2: Loop"), second])
    assert [c.body for c in shared] == ["Figure 2: Loop", "", ""]


def test_rejoined_paragraph_keeps_the_page_of_each_piece():
    first = " ".join(f"a{i}" for i in range(100))
    second = " ".join(f"b{i}" for i in range(100))
    result = chunks([el(0, "Start."), el(1, first), el(2, second, page=2)], max_words=100, overlap=0)
    assert [(c.page_start, c.page_end) for c in result] == [(1, 1), (1, 1), (2, 2)]


def test_chunks_carry_their_part():
    result = chunks([el(0, "a"), el(1, "b", "References"), el(2, "c", "A More"), el(3, "Table 1", "A More", TABLE)])
    assert [c.part for c in result] == [Part.MAIN, Part.REFERENCES, Part.APPENDIX, Part.APPENDIX]


def test_figures_without_captions_get_ids_from_their_pictures():
    icon, big = (el(i, "", kind=FIGURE, image_path=f"{i}.png") for i in range(2))
    assert chunks([icon, big])[1].chunk_id == chunks([big])[0].chunk_id


def test_ids_follow_content_not_position():
    before = chunks([el(0, "Hello."), el(1, "Bye.", "2 End"), el(2, "Bye.", "3 Out")])
    after = chunks([el(5, "Hello."), el(6, "Changed.", "2 End"), el(7, "Bye.", "3 Out")])
    assert before[0].chunk_id == after[0].chunk_id and before[2].chunk_id == after[2].chunk_id
    assert before[1].chunk_id != after[1].chunk_id
    twins = chunks([el(0, "Same."), el(1, "x", "2 End"), el(2, "Same.")])
    assert len({c.chunk_id for c in twins}) == 3


# --- storage ---


@pytest.fixture
def store_dir(tmp_path):
    document = ParsedDocument(2, (
        Element(0, 1, TEXT, "Intro", "Hello."),
        Element(1, 1, TABLE, "Intro", "Table 1", cells=(("ä", "1"),)),
        Element(2, 2, TEXT, "Intro", "Hidden."),
    ))
    with closing(Store(tmp_path)) as store:
        store.save("doc", "a.pdf", "1", document, [PageCheck(1), PageCheck(2, ("bad",))])
    return tmp_path


def rows(store_dir, sql):
    with closing(sqlite3.connect(store_dir / "ingestion.db")) as db:
        return db.execute(sql).fetchall()


def test_reads_only_ready_elements(store_dir):
    with closing(ChunkStore(store_dir)) as store:
        assert store.documents() == [("doc", "a.pdf")]
        elements = store.elements("doc")
    assert [e.content for e in elements] == ["Hello.", "Table 1"]
    assert elements[1].cells == (("ä", "1"),)


def test_saving_again_keeps_unchanged_chunks_and_their_vectors(store_dir):
    first, second = chunks([el(0, "Hello."), el(1, "Bye.", "2 End")])
    with closing(ChunkStore(store_dir)) as store:
        assert store.save("doc", first.settings, [first, second]) == (2, 0)
        store.db.execute("INSERT INTO embeddings VALUES (?, 'r', x'00')", (first.chunk_id,))
        store.db.commit()
        assert store.save("doc", first.settings, [first, second]) == (0, 0)
        assert store.save("doc", first.settings, [first]) == (0, 1)
        assert store.save("doc", "other", []) == (0, 0)
    assert rows(store_dir, "SELECT chunk_id FROM embeddings") == [(first.chunk_id,)]


def test_deleting_a_document_deletes_its_chunks(store_dir):
    (chunk,) = chunks([el(0, "Hello.")])
    with closing(ChunkStore(store_dir)) as store:
        store.save("doc", chunk.settings, [chunk])
        store.db.execute("DELETE FROM documents")
        store.db.commit()
    assert rows(store_dir, "SELECT * FROM chunks") == []


def test_command_chunks_everything_and_a_rerun_changes_nothing(store_dir, capsys):
    from chunking_pipeline.chunking import main

    args = ["--store-dir", str(store_dir), "--max-words", "300", "--overlap", "20"]
    assert main(args) == 0
    before = rows(store_dir, "SELECT * FROM chunks ORDER BY chunk_id")
    assert {row[2] for row in before} == {"300w-20o"} and len(before) == 2
    assert main(args) == 0
    assert rows(store_dir, "SELECT * FROM chunks ORDER BY chunk_id") == before
    assert json.dumps(before)
