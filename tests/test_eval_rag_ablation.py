"""Unit test cho script ablation k ∈ {3, 5, 10} đưa vào LLM (scripts/eval_rag_ablation.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_rag_ablation as mod
from src.generate import REFUSAL_TEXT


class _FakeRetriever:
    def __init__(self, ranked_ids: list[str]):
        self._ranked_ids = ranked_ids

    def retrieve(self, query: str, top_k: int = 10):
        return [(did, float(len(self._ranked_ids) - i)) for i, did in enumerate(self._ranked_ids[:top_k])]


def test_load_domain_dev_rejects_test_split(tmp_path):
    bad = tmp_path / "gold_bad.jsonl"
    bad.write_text(json.dumps({"id": "T1", "question": "Q?", "split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="không thuộc dev"):
        mod.load_domain_dev(bad)


def test_gold_relevant_id():
    assert mod.gold_relevant_id({"in_scope": True, "article": 8, "clause": 2}) == "dieu8_khoan2"
    assert mod.gold_relevant_id({"in_scope": True, "article": 15, "clause": None}) == "dieu15"
    assert mod.gold_relevant_id({"in_scope": False, "article": None, "clause": None}) is None


def test_evaluate_for_k_metrics_and_refusal():
    chunk_texts = {
        "dieu8_khoan2": "Thủ trưởng đơn vị đào tạo quyết định.",
        "dieu1_khoan1": "Quy chế đào tạo đại học.",
        "dieu2_khoan1": "Phân cấp quản lý.",
    }
    bm25 = _FakeRetriever(["dieu8_khoan2", "dieu1_khoan1", "dieu2_khoan1"])
    dense = _FakeRetriever(["dieu8_khoan2", "dieu1_khoan1", "dieu2_khoan1"])

    rows = [
        {
            "id": "B05",
            "question": "Ai quyết định?",
            "in_scope": True,
            "article": 8,
            "clause": 2,
            "answers": ["Thủ trưởng đơn vị đào tạo"],
        },
        {
            "id": "C01",
            "question": "Câu ngoài phạm vi?",
            "in_scope": False,
            "article": None,
            "clause": None,
            "answers": [],
        },
    ]

    def fake_gen(messages, sampling):
        user_msg = messages[-1]["content"]
        if "ngoài phạm vi" in user_msg:
            return REFUSAL_TEXT
        return "Thủ trưởng đơn vị đào tạo"

    summary, items = mod.evaluate_for_k(
        k=3,
        rows=rows,
        generate_fn=fake_gen,
        bm25_retriever=bm25,
        dense_retriever=dense,
        chunk_texts=chunk_texts,
        rrf_k=60,
    )

    assert summary["top_k"] == 3
    assert summary["n_total"] == 2
    assert summary["n_in_scope"] == 1
    assert summary["n_out_of_scope"] == 1
    assert summary["retrieval_recall_in_scope"] == 1.0
    assert summary["em_in_scope"] == 1.0
    assert summary["f1_in_scope"] == 1.0
    assert summary["false_refusal_rate"] == 0.0
    assert summary["correct_refusal_rate"] == 1.0
    assert summary["cjk_rate"] == 0.0
    assert summary["invalid_citation_queries"] == 0
    assert len(items) == 2


def test_format_markdown_table():
    summaries = [
        {
            "top_k": 3,
            "retrieval_recall_in_scope": 0.963,
            "em_in_scope": 0.5,
            "f1_in_scope": 0.75,
            "false_refusal_rate": 0.0,
            "correct_refusal_rate": 1.0,
            "cjk_rate": 0.0,
            "mean_total_seconds": 1.234,
        }
    ]
    md = mod.format_markdown_table(summaries)
    assert "| 3 | 0.9630 | 0.5000 | 0.7500 | 0.0000 | 1.0000 | 0.0000 | 1.234 |" in md
