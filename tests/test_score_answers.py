"""Unit test cho scripts/score_answers.py (chỉ số tự động của Bảng 3)."""
import pytest

from scripts.score_answers import score_system
from src.generate import REFUSAL_TEXT

GOLD = [
    {"id": "A", "in_scope": True, "answers": ["hai tuần"]},
    {"id": "B", "in_scope": True, "answers": ["phòng đào tạo"]},
    {"id": "C", "in_scope": False, "answers": []},
]


def rows(a, b, c):
    return [{"id": "A", "answer": a}, {"id": "B", "answer": b}, {"id": "C", "answer": c},
            {"id": "ngoài split", "answer": "x"}]


def test_citations_are_stripped_and_out_of_scope_is_excluded_from_em_f1():
    out = score_system(GOLD, rows("Hai tuần [1].", REFUSAL_TEXT, REFUSAL_TEXT))
    assert (out["em"], out["f1"]) == (50.0, 50.0)
    assert (out["all_em"], out["n_in_scope"], out["n_out_of_scope"]) == (66.67, 2, 1)
    assert (out["fixed_refusal_in_scope"], out["fixed_refusal_out_of_scope"], out["cjk"]) == (1, 1, 0)


def test_cjk_is_counted():
    assert score_system(GOLD, rows("两周", "phòng đào tạo", REFUSAL_TEXT))["cjk"] == 1


@pytest.mark.parametrize("bad", [
    rows("", "x", "y"),
    rows("x", "y", "z")[1:],
    rows("x", "y", "z") + [{"id": "A", "answer": "x"}],
    [{"id": "A", "answer": "x", "error": "429"}] + rows("x", "y", "z")[1:],
])
def test_incomplete_or_failed_runs_are_rejected(bad):
    with pytest.raises(ValueError):
        score_system(GOLD, bad)
