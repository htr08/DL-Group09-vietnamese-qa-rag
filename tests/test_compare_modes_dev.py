"""Unit test cho scripts/compare_modes_dev.py: ghép hai chế độ theo id và tổng hợp, không cần GPU."""
import pytest

from scripts.compare_modes_dev import compare_modes, load_generation_items
from src.generate import REFUSAL_TEXT

GOLD = [
    {"id": "A01", "question": "q1", "in_scope": True, "answers": ["4 lần", "mỗi năm 4 lần"]},
    {"id": "A02", "question": "q2", "in_scope": True, "answers": ["30 ngày"]},
    {"id": "A03", "question": "q3", "in_scope": False, "answers": []},
]


def gen(qid, answer, in_scope=True):
    return {"id": qid, "question": "q" + qid[-1], "in_scope": in_scope, "answer": answer, "sources": ["a", "b"],
            "first_gold_rank": 1 if in_scope else None, "retrieval_seconds": 0.02, "generation_seconds": 2.0}


def ext(qid, answer, refusal=False, in_scope=True):
    return {"id": qid, "question": "q" + qid[-1], "in_scope": in_scope, "answer": answer, "refusal": refusal, "sources": ["a", "b"],
            "first_gold_rank": 1 if in_scope else None, "source_is_gold": True if in_scope else None,
            "retrieval_seconds": 0.02, "extract_seconds": 0.1}


GEN = [gen("A01", "Hội đồng họp 4 lần trong năm [1]."), gen("A02", REFUSAL_TEXT),
       gen("A03", REFUSAL_TEXT, in_scope=False)]
EXT = [ext("A01", "4 lần"), ext("A02", REFUSAL_TEXT, refusal=True), ext("A03", REFUSAL_TEXT, refusal=True, in_scope=False)]


def test_compare_modes_counts_refusals_and_scores_in_scope_only():
    out = compare_modes(GOLD, GEN, EXT)
    s = out["summary"]
    assert (s["n_items"], s["n_in_scope"], s["n_out_of_scope"]) == (3, 2, 1)
    assert s["in_scope_refused"] == {"generation": 1, "extractive": 1, "both": 1}
    assert s["out_of_scope_refused"] == {"generation": 1, "extractive": 1, "both": 1}
    assert s["in_scope_extractive_em"] == 50.0  # A01 đúng, A02 bị từ chối
    assert s["in_scope_generation_contains_gold"] == 1
    rows = {r["id"]: r for r in out["items"]}
    assert rows["A01"]["extractive_em"] is True and rows["A01"]["extractive_f1"] == 100.0
    # Câu sinh "Hội đồng họp 4 lần trong năm" có chứa đáp án nhưng F1 token thấp hơn 100.
    assert 0 < rows["A01"]["generation_f1"] < 100 and rows["A01"]["generation_contains_gold"] is True
    assert rows["A02"]["generation_f1"] == 0.0
    assert rows["A03"]["generation_f1"] is None and rows["A03"]["extractive_em"] is None


def test_compare_modes_reports_seconds_per_question():
    s = compare_modes(GOLD, GEN, EXT)["summary"]
    assert s["median_seconds_per_question"] == {"generation": 2.02, "extractive": 0.12}


def test_compare_modes_rejects_mismatched_ids():
    with pytest.raises(ValueError, match="tập id không khớp"):
        compare_modes(GOLD, GEN[:2], EXT)


def test_compare_modes_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="id trùng"):
        compare_modes(GOLD, GEN + [GEN[0]], EXT)


def test_compare_modes_rejects_different_retrieval_lists():
    bad = [dict(e) for e in EXT]
    bad[0]["sources"] = ["x", "y"]
    with pytest.raises(ValueError, match="danh sách đoạn truy hồi khác"):
        compare_modes(GOLD, GEN, bad)


def test_compare_modes_rejects_different_question_text():
    for gen_rows, ext_rows in (([{**GEN[0], "question": "khác"}, *GEN[1:]], EXT),
                               (GEN, [{**EXT[0], "question": "khác"}, *EXT[1:]])):
        with pytest.raises(ValueError, match="câu hỏi không khớp"):
            compare_modes(GOLD, gen_rows, ext_rows)


def test_compare_modes_rejects_scope_mismatch():
    bad = [dict(g) for g in GEN]
    bad[0]["in_scope"] = False
    with pytest.raises(ValueError, match="in_scope không khớp"):
        compare_modes(GOLD, bad, EXT)


def test_load_generation_items_handles_both_result_layouts():
    assert load_generation_items({"items": GEN}, None) == GEN
    assert load_generation_items({"items": {"constrained": GEN, "unconstrained": []}}, "constrained") == GEN
    with pytest.raises(ValueError):
        load_generation_items({"items": {"constrained": GEN}}, None)
    with pytest.raises(ValueError):
        load_generation_items({"items": GEN}, "constrained")


def test_refusal_sentence_gets_zero_f1_even_if_tokens_overlap_gold():
    gold = [{"id": "A01", "question": "q1", "in_scope": True, "answers": ["Không tìm thấy thông tin"]}]
    out = compare_modes(gold, [gen("A01", REFUSAL_TEXT)], [ext("A01", REFUSAL_TEXT, refusal=True)])
    row = out["items"][0]
    assert row["generation_f1"] == 0.0 and row["extractive_f1"] == 0.0 and row["extractive_em"] is False
