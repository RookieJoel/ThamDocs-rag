"""Scoring answers, with ready-made chunks and replies."""

import json

from test_answer_pipeline import reply

from answer_eval import evaluate
from search_pipeline.rank import SearchableChunk


def test_scores_answers_citations_refusals_and_errors(tmp_path, monkeypatch, capsys):
    listed = {"source_file": "a.pdf", "page": 1, "kind": "text", "quote": "Cats sleep"}
    questions = [
        {"id": f"q{n}", "type": "text", "question": text, "answer": "Yes.", "found_in": [listed]}
        for n, text in enumerate(["right page", "wrong page", "refuses", "breaks"])
    ]
    traps = [{"id": "n1", "question": "refuses this trap"}, {"id": "n2", "question": "falls for it"}]
    (tmp_path / "q.json").write_text(json.dumps(questions))
    (tmp_path / "n.json").write_text(json.dumps(traps))
    chunks = [
        SearchableChunk("1", "a.pdf", "text", 1, 1, "T", "S", "Cats sleep."),
        SearchableChunk("2", "a.pdf", "text", 9, 9, "T", "S", "Dogs bark."),
    ]

    def ask(system, content):
        question = content[-1]["text"]
        if "breaks" in question:
            return reply(("Half", [0]), stop_reason="max_tokens")
        if "refuses" in question:
            return reply(("The documents don't say.", []))
        return reply(("Yes.", [0 if "right" in question else 1]))

    monkeypatch.setattr(evaluate, "load_model", lambda model: ask)
    monkeypatch.setattr(evaluate, "find_chunks", lambda texts, store_dir: [chunks] * len(texts))
    output = tmp_path / "out.json"
    args = ["--questions", str(tmp_path / "q.json"), "--unanswerable", str(tmp_path / "n.json"), "--output", str(output)]
    assert evaluate.main(args) == 0
    assert capsys.readouterr().out == (
        "answered: 2/3\ncites a source from the answer key: 1/3\nrefused the unanswerable: 1/2\nerrors: 1\n"
        "tokens: 6 in, 6 out\n"
    )
    rows = {row["id"]: row for row in json.loads(output.read_text())["rows"]}
    assert rows["q0"]["cited"] == ["a.pdf p1 text"]
    assert (rows["q1"]["search_found_it"], rows["q1"]["cites_a_listed_source"]) == (True, False)
    assert "max_tokens" in rows["q3"]["error"]
