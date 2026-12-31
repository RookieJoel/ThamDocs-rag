"""Answers from ready-made replies. Nothing is sent to Claude, and no search model is loaded."""

import base64
from types import SimpleNamespace

import httpx2
import pytest
from anthropic import APIConnectionError
from anthropic.types import Message

from answer_pipeline import answering, claude
from answer_pipeline.answer import NOTHING_CITED, answer, build_content, read_answer
from search_pipeline.rank import SearchableChunk
from search_pipeline.searching import Result

TEXT = SearchableChunk("t", "a.pdf", "text", 2, 3, "Paper", "1 Intro", "Cats sleep.")
TABLE = SearchableChunk("b", "a.pdf", "table", 5, 5, "Paper", "Paper", "Table 1: Naps")
FIGURE = SearchableChunk("f", "b.pdf", "figure", 7, 7, "Other", "2 Plots", "", "assets/f.png")
CHUNKS = [TEXT, TABLE, FIGURE]


def reply(*blocks, stop_reason="end_turn"):
    """Each block is a text and the indexes of the search results it cites."""
    content = [
        {"type": "text", "text": text, "citations": [
            {"type": "search_result_location", "search_result_index": index, "source": "s", "title": "t",
             "cited_text": "c", "start_block_index": 0, "end_block_index": 1} for index in cited] or None}
        for text, cited in blocks
    ]
    return Message.model_validate({
        "id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": stop_reason,
        "content": [{"type": "thinking", "thinking": "Hidden.", "signature": "s"}, *content],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    })


@pytest.fixture
def store_dir(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/f.png").write_bytes(b"picture")
    return tmp_path


def test_request_holds_every_chunk_with_its_pages_and_the_picture_after_its_result(store_dir):
    content = build_content("Why?", CHUNKS, store_dir)
    assert [block["type"] for block in content] == [
        "search_result", "search_result", "search_result", "text", "image", "text"]
    assert [block["source"] for block in content[:3]] == ["a.pdf p2-3", "a.pdf p5", "b.pdf p7"]
    assert [block["title"] for block in content[:2]] == ["Result 1: Paper > 1 Intro", "Result 2: Paper"]
    assert all(block["citations"] == {"enabled": True} for block in content[:3])
    assert content[0]["content"] == [{"type": "text", "text": "Cats sleep."}]
    assert content[2]["content"][0]["text"]  # the API refuses empty text
    assert base64.b64decode(content[4]["source"]["data"]) == b"picture"
    assert content[-1]["text"] == "Question: Why?"


def test_sources_are_numbered_in_the_order_they_are_cited():
    found = read_answer(reply(("Naps are long.", [1, 1]), (" Cats sleep.", [0, 1]), (" So there.", [])), CHUNKS)
    assert found.text == "Naps are long. [S1] Cats sleep. [S2] [S1] So there."
    assert (found.sources, found.found) == ([TABLE, TEXT], True)


def test_answer_without_a_source_is_not_shown():
    result = read_answer(reply(("The capital is Canberra.", [])), CHUNKS)
    assert (result.text, result.sources, result.found) == (NOTHING_CITED, [], False)
    assert read_answer(reply(), CHUNKS).text == NOTHING_CITED


@pytest.mark.parametrize("opening", ["The documents don't say.", "The documents don\u2019t say.", "**The documents don't say.**"])
def test_saying_the_documents_dont_say_counts_as_not_found(opening):
    text = f"{opening} They cover naps."
    result = read_answer(reply((text, [1])), CHUNKS)
    assert (result.text, result.sources, result.found) == (f"{text} [S1]", [TABLE], False)


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_half_an_answer_is_an_error(reason):
    with pytest.raises(RuntimeError, match=reason):
        read_answer(reply(("Cats", [0]), stop_reason=reason), CHUNKS)


def test_model_is_told_the_rules_and_gets_the_chunks(store_dir):
    asked = []

    def ask(system, content):
        asked.append((system, content))
        return reply(("Yes.", [0]))

    assert answer("Why?", [TEXT], store_dir, ask).text == "Yes. [S1]"
    [(system, content)] = asked
    assert "Do not add anything from your own knowledge" in system
    assert len(content) == 2


def test_claude_gets_the_rules_and_everything_in_the_message(monkeypatch):
    sent = []

    class Client:
        api_key = "key"
        messages = SimpleNamespace(create=lambda **request: sent.append(request) or "reply")

    monkeypatch.setattr(claude, "load_dotenv", lambda: None)
    monkeypatch.setattr(claude.anthropic, "Anthropic", Client)
    content = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    assert claude.load_model()("Rules.", content) == "reply"
    assert sent == [{
        "model": "claude-sonnet-5-6", "max_tokens": claude.MAX_TOKENS, "system": "Rules.",
        "messages": [{"role": "user", "content": content}],
    }]


def test_missing_picture_is_reported_without_a_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(answering, "load_model", lambda: None)
    monkeypatch.setattr(answering, "search", lambda *_: [Result(FIGURE, 1.0)])
    assert answering.main(["Why?", "--store-dir", str(tmp_path)]) == 1
    assert "no answer: " in capsys.readouterr().err


def test_missing_sign_in_stops_before_the_slow_search(monkeypatch, capsys):
    class Client:
        api_key = auth_token = credentials = None

    monkeypatch.setattr(claude, "load_dotenv", lambda: None)
    monkeypatch.setattr(claude.anthropic, "Anthropic", Client)
    monkeypatch.setattr(answering, "search", lambda *_: pytest.fail("searched"))
    assert answering.main(["Why?"]) == 1
    assert "not signed in" in capsys.readouterr().err


def test_command_prints_the_answer_and_its_sources(store_dir, monkeypatch, capsys):
    monkeypatch.setattr(answering, "load_model", lambda: lambda system, content: reply(("Naps are long.", [1])))
    searched = []

    def search(*args):
        searched.append(args)
        return [Result(chunk, 1.0) for chunk in CHUNKS]

    monkeypatch.setattr(answering, "search", search)
    assert answering.main([" Why? ", "--store-dir", str(store_dir), "--settings", "200w-50o"]) == 0
    assert searched == [("Why?", store_dir, "200w-50o")]
    assert capsys.readouterr().out == "Naps are long. [S1]\n\nSources:\n[S1] a.pdf p5, table: Paper\n"


def test_connection_trouble_is_reported_without_a_traceback(store_dir, monkeypatch, capsys):
    def ask(system, content):
        raise APIConnectionError(request=httpx2.Request("POST", "https://example.com"))

    monkeypatch.setattr(answering, "load_model", lambda: ask)
    monkeypatch.setattr(answering, "search", lambda *_: [Result(TEXT, 1.0)])
    assert answering.main(["Why?", "--store-dir", str(store_dir)]) == 1
    assert "no answer: Connection error" in capsys.readouterr().err


def test_empty_question_and_missing_chunks_are_explained(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(answering, "load_model", lambda: None)
    for args, message in ((["  "], "question is empty"), (["Why?", "--store-dir", str(tmp_path)], "no ingestion.db")):
        with pytest.raises(SystemExit):
            answering.main(args)
        assert message in capsys.readouterr().err
