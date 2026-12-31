import json
import sys

import pytest

from parser_eval import new_label, score
from parser_eval.metrics import Ratio, is_in_order, normalize, score_figures, score_tables
from parser_eval.schema import Category, FigureLabel, PageLabel, PagePrediction, Table, load_pages

HEADER = ["ID", "Name", "Count"]
TABLE = Table(cells=[HEADER, ["1", "alpha", "14"], ["2", "beta", "21"]])


def make_label(**changes):
    base = {"page_id": "doc-p001", "source_file": "doc.pdf", "page": 1, "category": "text", "verified": True}
    return PageLabel(**{"reading_order": ["first", "second"], **base, **changes})


def test_normalize_ignores_ligatures_spacing_and_line_break_hyphens():
    assert normalize("Eﬀective  en-\nforcement") == "effective enforcement"


def test_reading_order_fails_when_columns_are_swapped():
    assert is_in_order(["left", "right"], "left column, right column")
    assert not is_in_order(["left", "right"], "right column, left column")


def test_perfect_table_scores_full():
    assert score_tables([TABLE], [TABLE]) == Ratio(9, 9)


def test_wrong_number_loses_one_cell():
    wrong = Table(cells=[HEADER, ["1", "alpha", "41"], ["2", "beta", "21"]])
    assert score_tables([TABLE], [wrong]) == Ratio(8, 9)


def test_missing_row_does_not_fail_the_rows_below():
    assert score_tables([TABLE], [Table(cells=[HEADER, ["2", "beta", "21"]])]) == Ratio(6, 9)


def test_shifted_columns_score_zero():
    shifted = Table(cells=[["", *row] for row in TABLE.cells])
    assert score_tables([TABLE], [shifted]) == Ratio(0, 9)


def test_extra_cells_lower_the_score():
    extra = Table(cells=[*TABLE.cells, ["3", "invented", "99"]])
    assert score_tables([TABLE], [extra]) == Ratio(9, 12)


def test_missing_table_scores_zero_and_order_does_not_matter():
    other = Table(cells=[["x", "y"], ["5", "6"]])
    assert score_tables([TABLE, other], [other]) == Ratio(4, 13)
    assert score_tables([TABLE, other], [other, TABLE]) == Ratio(13, 13)


def test_figure_facts_accept_any_wording_but_not_partial_numbers():
    figure = FigureLabel(key_facts=[["rises", "increases"], ["5"]])
    assert score_figures([figure], ["Revenue increases to 15.5"]) == Ratio(1, 2)
    assert score_figures([figure], ["Revenue rises to 5."]) == Ratio(2, 2)


def test_missing_prediction_counts_as_failure():
    scores = score.score_page(make_label(tables=[TABLE]), None).scores
    assert scores["table cells"] == Ratio(0, 9)
    assert scores["reading order"] == Ratio(0, 1)
    assert scores["good pages kept"] == Ratio(0, 1)


def test_bad_page_must_be_flagged():
    label = make_label(should_flag=True, reading_order=[])
    assert score.score_page(label, PagePrediction(page_id="doc-p001", flagged=True)).scores == {
        "bad pages caught": Ratio(1, 1)
    }


def test_verified_label_must_have_something_to_score():
    with pytest.raises(ValueError, match="something to score"):
        make_label(reading_order=[])


def test_load_pages_names_the_broken_file_and_skips_macos_metadata(tmp_path):
    (tmp_path / "._doc.json").write_bytes(b"\x00\x05\x16\x07")
    assert load_pages(tmp_path, PageLabel) == {}
    (tmp_path / "doc.json").write_text('{"page_id": "doc", "typo": 1}')
    with pytest.raises(ValueError, match="doc.json"):
        load_pages(tmp_path, PageLabel)


def run_score(monkeypatch, eval_dir):
    monkeypatch.setattr(sys, "argv", ["score", "fake", "--eval-dir", str(eval_dir)])
    return score.main()


def test_score_command_ignores_unverified_labels(tmp_path, monkeypatch, capsys):
    labels, predictions = tmp_path / "labels", tmp_path / "predictions" / "fake"
    labels.mkdir()
    predictions.mkdir(parents=True)
    draft = make_label(verified=False)
    (labels / "doc-p001.json").write_text(draft.model_dump_json())
    assert run_score(monkeypatch, tmp_path) == 1

    (labels / "doc-p001.json").write_text(make_label().model_dump_json())
    output = {"page_id": "doc-p001", "text": "first then second", "seconds": 0.5}
    (predictions / "doc-p001.json").write_text(json.dumps(output))
    assert run_score(monkeypatch, tmp_path) == 0
    assert "PASS" in capsys.readouterr().out


def test_new_label_never_overwrites(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"")
    monkeypatch.setattr(new_label, "render_page", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["new_label", str(pdf), "7", "table", "--eval-dir", str(tmp_path)])
    assert new_label.main() == 0
    label = load_pages(tmp_path / "labels", PageLabel)["doc-p007"]
    assert (label.category, label.verified) == (Category.TABLE, False)
    assert new_label.main() == 1


@pytest.mark.parametrize(
    ("snippet", "text"),
    [
        ("multi-column", "a multi-\ncolumn page"),
        ("Enforce", "EN-\nFORCE"),
        ("2010-2020", "from 2010–2020"),
        ("state-of-the-art", "state‐of‐the‐art"),
    ],
)
def test_hyphen_variants_match(snippet, text):
    assert is_in_order([snippet], text)


def test_hyphens_between_digits_are_kept():
    assert normalize("10-20") != normalize("1020")


@pytest.mark.parametrize(
    ("fact", "description"),
    [("5", "fell by -5"), ("5", "fell by −5%"), ("1", "1,500 users"), ("500", "1,500 users"), ("5", "3,5")],
)
def test_figure_facts_reject_different_numbers(fact, description):
    assert score_figures([FigureLabel(key_facts=[[fact]])], [description]) == Ratio(0, 1)


@pytest.mark.parametrize(
    ("fact", "description"),
    [("5", "a range of 3-5"), ("5", "5, then 6"), ("-5", "fell by −5%"), ("1,500", "1,500 users")],
)
def test_figure_facts_accept_the_same_number(fact, description):
    assert score_figures([FigureLabel(key_facts=[[fact]])], [description]) == Ratio(1, 1)


def test_exact_table_wins_a_tie_whatever_the_output_order():
    bigger = Table(cells=[*TABLE.cells, ["3", "junk", "99"]])
    assert score_tables([TABLE], [bigger, TABLE]) == Ratio(9, 9)


@pytest.mark.parametrize("category", list(Category))
def test_unedited_label_cannot_be_verified(category, tmp_path):
    draft = new_label.blank_label(tmp_path / "doc.pdf", 1, category)
    with pytest.raises(ValueError, match="TODO"):
        PageLabel.model_validate({**draft.model_dump(), "verified": True, "should_flag": True})


@pytest.mark.parametrize(
    ("labeled", "parsed"), [("55.6 ± 2.7", "55.6±2.7"), ("51.70 C", "51.70C"), ("(% Tasks)", "( % Tasks )"), ("Δ", "∆")]
)
def test_cell_spacing_around_symbols_and_superscripts_is_ignored(labeled, parsed):
    assert score_tables([Table(cells=[[labeled]])], [Table(cells=[[parsed]])]) == Ratio(1, 1)


@pytest.mark.parametrize(("labeled", "parsed"), [("14", "1 4"), ("Eval injection", "Evalinjection"), ("28.57%", "28.57% 0%")])
def test_cell_spacing_inside_words_and_numbers_still_counts(labeled, parsed):
    assert score_tables([Table(cells=[[labeled]])], [Table(cells=[[parsed]])]).hits == 0
