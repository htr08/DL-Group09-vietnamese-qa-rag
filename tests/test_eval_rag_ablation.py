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


def _build_12_chunks():
    chunks = {f"dieu{i}_khoan1": f"Nội dung điều {i} khoản 1." for i in range(1, 13)}
    chunks["dieu8_khoan2"] = "Thủ trưởng đơn vị đào tạo quyết định."
    chunks["dieu9_khoan1"] = "Chậm nhất trước ngày 30 tháng 6."
    chunks["dieu12_khoan1"] = "Tạo lỗi trích dẫn ở đây."
    return chunks


def test_load_domain_dev_rejects_test_split(tmp_path):
    bad = tmp_path / "gold_bad.jsonl"
    bad.write_text(json.dumps({"id": "T1", "question": "Q?", "split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="không thuộc dev"):
        mod.load_domain_dev(bad)


def test_gold_relevant_id():
    assert mod.gold_relevant_id({"in_scope": True, "article": 8, "clause": 2}) == "dieu8_khoan2"
    assert mod.gold_relevant_id({"in_scope": True, "article": 15, "clause": None}) == "dieu15"
    assert mod.gold_relevant_id({"in_scope": False, "article": None, "clause": None}) is None


def test_strip_citations_and_contains_answer():
    cleaned = mod.strip_citations("Thủ trưởng đơn vị đào tạo [1] quyết định [2].")
    assert "[1]" not in cleaned and "[2]" not in cleaned
    assert mod.contains_gold_answer(cleaned, ["Thủ trưởng đơn vị đào tạo"]) is True
    assert mod.has_gold_citation("Theo [1] đúng.", ["dieu8_khoan2", "dieu1_khoan1"], "dieu8_khoan2") is True
    assert mod.has_gold_citation("Theo [2] sai.", ["dieu8_khoan2", "dieu1_khoan1"], "dieu8_khoan2") is False


def test_pool_prefix_invariant_and_k_metrics():
    """Đảm bảo pool cố định: k=3 luôn là tiền tố của k=5, len(sources)==k, và fake_gen dựa trên ngữ cảnh."""
    chunk_texts = _build_12_chunks()
    # Cố tình đặt dieu8_khoan2 ở rank 1, dieu9_khoan1 ở rank 4 (chỉ lọt vào k=5, không lọt k=3)
    bm25_order = [
        "dieu8_khoan2", "dieu1_khoan1", "dieu2_khoan1", "dieu9_khoan1",
        "dieu3_khoan1", "dieu4_khoan1", "dieu5_khoan1", "dieu6_khoan1",
        "dieu7_khoan1", "dieu10_khoan1", "dieu11_khoan1", "dieu12_khoan1",
    ]
    dense_order = [
        "dieu8_khoan2", "dieu2_khoan1", "dieu1_khoan1", "dieu9_khoan1",
        "dieu4_khoan1", "dieu3_khoan1", "dieu5_khoan1", "dieu6_khoan1",
        "dieu7_khoan1", "dieu10_khoan1", "dieu11_khoan1", "dieu12_khoan1",
    ]
    bm25 = _FakeRetriever(bm25_order)
    dense = _FakeRetriever(dense_order)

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
            "id": "B12",
            "question": "Hạn giao chỉ tiêu?",
            "in_scope": True,
            "article": 9,
            "clause": 1,
            "answers": ["trước ngày 30 tháng 6"],
        },
        {
            "id": "OOS1",
            "question": "Học phí ngành mới?",
            "in_scope": False,
            "article": None,
            "clause": None,
            "answers": [],
        },
    ]

    def context_aware_gen(messages, sampling):
        # Quyết định câu trả lời dựa trên ngữ cảnh (NGỮ CẢNH:), không dựa vào câu hỏi
        content = messages[-1]["content"]
        ctx_part, _, q_part = content.partition("CÂU HỎI:")
        if "Ai quyết định?" in q_part and "Thủ trưởng đơn vị đào tạo" in ctx_part:
            return "Thủ trưởng đơn vị đào tạo [1]"
        if "Hạn giao chỉ tiêu?" in q_part and "30 tháng 6" in ctx_part:
            return "trước ngày 30 tháng 6 [4]"
        return REFUSAL_TEXT

    pool = mod.retrieve_pool_for_rows(
        rows=rows,
        bm25_retriever=bm25,
        dense_retriever=dense,
        chunk_texts=chunk_texts,
        pool_k=10,
        rrf_k=60,
    )

    s3, items3, vec3 = mod.evaluate_for_k(
        k=3, rows=rows, generate_fn=context_aware_gen,
        bm25_retriever=bm25, dense_retriever=dense, chunk_texts=chunk_texts,
        pool_by_id=pool, warmup=False,
    )
    s5, items5, vec5 = mod.evaluate_for_k(
        k=5, rows=rows, generate_fn=context_aware_gen,
        bm25_retriever=bm25, dense_retriever=dense, chunk_texts=chunk_texts,
        pool_by_id=pool, warmup=False,
    )

    assert all(len(it["sources"]) == 3 for it in items3)
    assert all(len(it["sources"]) == 5 for it in items5)
    for it3, it5 in zip(items3, items5):
        assert it3["sources"] == it5["sources"][:3]

    # Ở k=3: B12 chưa vào top-3 nên recall=0.5, bị từ chối sai=0.5 (1/2), EM=0.5
    assert s3["retrieval_recall_in_scope"] == 0.5
    assert s3["false_refusal_rate"] == 0.5
    assert s3["em_in_scope"] == 0.5
    # Ở k=5: dieu9_khoan1 (rank 4) vào top-5 nên recall=1.0, false_refusal=0.0, EM=1.0
    assert s5["retrieval_recall_in_scope"] == 1.0
    assert s5["false_refusal_rate"] == 0.0
    assert s5["em_in_scope"] == 1.0
    assert s5["correct_refusal_rate"] == 1.0
    assert s5["gold_citation_rate"] == 1.0

    # Kiểm tra Paired Bootstrap CI
    cis = mod.compute_paired_ci({3: vec3["f1_in_scope"], 5: vec5["f1_in_scope"]}, ks=[3, 5], n_resamples=200)
    assert len(cis) == 1
    assert cis[0]["comparison"] == "k=3 - k=5"
    assert cis[0]["estimate"] < 0.0


def test_oos_hallucination_and_invalid_citations():
    """Kiểm tra bắt được lỗi OOS không từ chối và citation vượt quá k."""
    chunk_texts = _build_12_chunks()
    order = [f"dieu{i}_khoan1" for i in range(1, 13)]
    bm25 = _FakeRetriever(order)
    dense = _FakeRetriever(order)

    rows = [
        {"id": "B01", "question": "Câu 1?", "in_scope": True, "article": 1, "clause": 1, "answers": ["đáp án"]},
        {"id": "OOS", "question": "Câu OOS?", "in_scope": False, "article": None, "clause": None, "answers": []},
    ]

    def bad_gen(messages, sampling):
        # Cố tình trả lời bịa đặt cả OOS và trích dẫn [99] vượt k=3
        return "Bịa đặt [99]."

    summary, _, _ = mod.evaluate_for_k(
        k=3, rows=rows, generate_fn=bad_gen,
        bm25_retriever=bm25, dense_retriever=dense, chunk_texts=chunk_texts,
        warmup=False,
    )
    assert summary["correct_refusal_rate"] == 0.0
    assert summary["invalid_citation_queries"] == 2
    assert summary["gold_citation_rate"] == 0.0


def test_rerank_doc_titles_changes_order():
    """Đảm bảo doc_titles truyền vào retrieve_pool_for_rows có tác dụng rerank."""
    chunk_texts = _build_12_chunks()
    order = [f"dieu{i}_khoan1" for i in range(1, 13)]
    bm25 = _FakeRetriever(order)
    dense = _FakeRetriever(order)
    rows = [{"id": "Q1", "question": "học bổng sinh viên", "in_scope": True, "article": 5, "clause": 1, "answers": ["x"]}]

    pool_no_rerank = mod.retrieve_pool_for_rows(rows, bm25, dense, chunk_texts, pool_k=5, doc_titles=None)
    pool_rerank = mod.retrieve_pool_for_rows(
        rows, bm25, dense, chunk_texts, pool_k=5,
        doc_titles={"dieu5_khoan1": "Quy định học bổng sinh viên"},
    )
    ids_no = [c["id"] for c in pool_no_rerank["Q1"]["contexts"]]
    ids_yes = [c["id"] for c in pool_rerank["Q1"]["contexts"]]
    assert ids_yes[0] == "dieu5_khoan1"
    assert ids_yes != ids_no


def test_resolve_output_dir_protects_official_results(tmp_path):
    assert mod.resolve_output_dir(None, dry_run=False, limit=None) == mod.DEFAULT_OUT_DIR
    assert mod.resolve_output_dir(None, dry_run=True, limit=None) == mod.DEFAULT_DRY_RUN_OUT_DIR
    assert mod.resolve_output_dir(None, dry_run=False, limit=5) == mod.DEFAULT_DRY_RUN_OUT_DIR
    assert mod.resolve_output_dir(tmp_path, dry_run=True, limit=5) == tmp_path


def test_main_dry_run_writes_all_artifacts(tmp_path, monkeypatch):
    chunk_texts = _build_12_chunks()
    order = [f"dieu{i}_khoan1" for i in range(1, 13)]
    fake_ret = _FakeRetriever(order)

    monkeypatch.setattr(mod, "load_bm25", lambda corpus: fake_ret)
    monkeypatch.setattr(mod, "load_dense", lambda corpus: fake_ret)
    monkeypatch.setattr(mod, "load_domain_chunk_texts", lambda: chunk_texts)
    monkeypatch.setattr(
        mod,
        "load_domain_dev",
        lambda limit=None: [
            {"id": "B01", "question": "Q1?", "in_scope": True, "article": 1, "clause": 1, "answers": ["nội dung"]},
            {"id": "OOS", "question": "Q2?", "in_scope": False, "article": None, "clause": None, "answers": []},
        ][:limit],
    )
    monkeypatch.setattr(
        sys, "argv",
        ["eval_rag_ablation.py", "--dry-run", "--ks", "3", "5", "--output-dir", str(tmp_path)],
    )

    mod.main()

    for fname in ["summary.json", "summary.md", "items.jsonl", "blind_items.jsonl", "blind_key.json"]:
        assert (tmp_path / fname).exists(), f"Thiếu file {fname}"

    summary_json = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["dry_run"] is True
    assert summary_json["retrieval_pool_k"] == 10
    assert len(summary_json["summaries"]) == 2
    blind_lines = (tmp_path / "blind_items.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(blind_lines) == 4
    first_blind = json.loads(blind_lines[0])
    assert "top_k" not in first_blind
    assert "sources" not in first_blind
