import json
import sys

import pytest

import scripts.run_eval as run_eval


class FakeRetriever:
    def __init__(self, ids):
        self.ids = ids
        self.doc_ids = ids

    def retrieve(self, query, top_k=10):
        return [(doc_id, 1.0 / (i + 1)) for i, doc_id in enumerate(self.ids[:top_k])]


QUERIES = [{"question": "q", "relevant_id": "dieu5_khoan2"}]


def test_article_level_metrics_only_when_requested():
    retriever = FakeRetriever(["dieu5_khoan1", "dieu5_khoan2_w0"])

    default, _ = run_eval.evaluate_retriever(retriever, QUERIES, [1, 3], "fake")
    assert "R@1_dieu" not in default and "MRR@10_dieu" not in default

    metrics, _ = run_eval.evaluate_retriever(retriever, QUERIES, [1, 3], "fake", article_level=True)
    # Mức Khoản: chunk đúng ở hạng 2; mức Điều: chunk cùng Điều ở hạng 1.
    assert (metrics["R@1"], metrics["R@3"], metrics["MRR@10"]) == (0.0, 1.0, 0.5)
    assert (metrics["R@1_dieu"], metrics["R@3_dieu"], metrics["MRR@10_dieu"]) == (1.0, 1.0, 1.0)


def test_hybrid_article_level_metrics():
    retriever = FakeRetriever(["dieu5_khoan1", "dieu5_khoan2"])
    metrics, _ = run_eval.evaluate_hybrid(
        retriever, retriever, QUERIES, [1, 3], rrf_k=60, article_level=True
    )
    assert (metrics["R@1"], metrics["R@3"]) == (0.0, 1.0)
    assert (metrics["R@1_dieu"], metrics["MRR@10_dieu"]) == (1.0, 1.0)


def test_evaluate_hybrid_applies_title_rerank_only_when_requested():
    retriever = FakeRetriever(["d1", "d2"])
    titles = {"d1": "Giới thiệu chung", "d2": "Quy chế đào tạo tín chỉ đại học"}
    queries = [{"question": "đào tạo tín chỉ", "relevant_id": "d2"}]

    plain, _ = run_eval.evaluate_hybrid(retriever, retriever, queries, [1, 3], doc_titles=titles)
    reranked, _ = run_eval.evaluate_hybrid(retriever, retriever, queries, [1, 3], doc_titles=titles, do_rerank=True)

    assert plain["R@1"] == 0.0  # có titles nhưng không yêu cầu rerank
    assert reranked["R@1"] == 1.0


def test_k_larger_than_default_depth_is_not_truncated():
    ids = [f"dieu{i}_khoan1" for i in range(30)]
    queries = [{"question": "q", "relevant_id": "dieu24_khoan1"}]  # nằm ở hạng 25

    single, _ = run_eval.evaluate_retriever(FakeRetriever(ids), queries, [25], "fake")
    hybrid, _ = run_eval.evaluate_hybrid(FakeRetriever(ids), FakeRetriever(ids), queries, [25])

    assert single["R@25"] == 1.0
    assert hybrid["R@25"] == 1.0


def _run_main(monkeypatch, tmp_path, argv):
    """Chạy main() với retriever giả; kết quả JSON ghi vào tmp_path."""
    ids = ["a_1", "b_1", "c_1"]
    queries = [{"question": f"q{i}", "relevant_id": rid, "answerable": True} for i, rid in enumerate(ids)]
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", *argv])
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "load_viquad_dev_queries", lambda: queries)
    monkeypatch.setattr(run_eval, "load_doc_titles", lambda corpus: {"a_1": "tiêu đề"})
    monkeypatch.setattr(run_eval, "load_bm25", lambda corpus: FakeRetriever(ids))
    monkeypatch.setattr(run_eval, "load_dense", lambda corpus: FakeRetriever(ids[::-1]))
    run_eval.main()
    return json.loads((tmp_path / "docs" / "results" / "retrieval_viquad_dev.json").read_text(encoding="utf-8"))


def _run_samsung_main(monkeypatch, tmp_path):
    ids = ["a_1", "b_1"]
    queries = [
        {
            "id": "S01",
            "question": "q1",
            "relevant_id": "a_1",
            "relevant_ids": ["a_1"],
            "token_overlap_level": "brand_only",
            "query_latin_term_group": "brand_only",
        },
        {
            "id": "S02",
            "question": "q2",
            "relevant_id": "b_1",
            "relevant_ids": ["b_1"],
            "token_overlap_level": "technical_loanword",
            "query_latin_term_group": "technical_loanword",
        },
    ]
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--split", "samsung", "--method", "all"])
    results_dir = tmp_path / "docs" / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "retrieval_samsung.md").write_text(
        "<!-- BEGIN GENERATED RESULTS -->\n<!-- END GENERATED RESULTS -->\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "load_samsung_queries", lambda: queries)
    monkeypatch.setattr(run_eval, "load_doc_titles", lambda corpus: {})
    monkeypatch.setattr(run_eval, "load_bm25", lambda corpus: FakeRetriever(ids))
    monkeypatch.setattr(run_eval, "load_dense", lambda corpus: FakeRetriever(ids[::-1]))
    run_eval.main()
    result_path = tmp_path / "docs" / "results" / "retrieval_samsung.json"
    return json.loads(result_path.read_text(encoding="utf-8"))


def test_main_records_ci_and_rerank_parameters_in_json(monkeypatch, tmp_path):
    result = _run_main(monkeypatch, tmp_path, ["--split", "viquad_dev", "--method", "all"])

    assert result["bootstrap_ci"]["n_resamples"] == run_eval.CI_N_RESAMPLES
    assert result["bootstrap_ci"]["seed"] == run_eval.CI_SEED
    assert result["rerank_beta"] == run_eval.DEFAULT_TITLE_BETA
    assert result["rrf_k"] in (15, 60)
    assert result["commit_hash"]
    rerank_ci = result["bootstrap_ci_rerank"]
    assert rerank_ci["comparison"].startswith("Hybrid + Rerank Title")
    assert rerank_ci["n_resamples"] == run_eval.CI_N_RESAMPLES and rerank_ci["seed"] == run_eval.CI_SEED


def test_samsung_main_uses_one_seed_for_overall_and_stratified_ci(monkeypatch, tmp_path):
    result = _run_samsung_main(monkeypatch, tmp_path)

    seeds = {result["bootstrap_ci"]["seed"]}
    seeds.update(
        ci["seed"]
        for metrics in result["bootstrap_ci_detailed"].values()
        for ci in metrics.values()
    )
    seeds.update(
        ci["seed"]
        for comparisons in result["stratified_bootstrap_ci"].values()
        for metrics in comparisons["comparisons"].values()
        for ci in metrics.values()
    )
    assert seeds == {run_eval.CI_SEED}


def test_paired_ci_info_rejects_different_number_of_questions():
    with pytest.raises(ValueError):
        run_eval.paired_ci_info("a vs b", [1.0, 0.0], [1.0])


def test_main_reports_when_ci_is_skipped(monkeypatch, tmp_path, capsys):
    result = _run_main(monkeypatch, tmp_path, ["--split", "viquad_dev", "--method", "hybrid"])

    assert result["bootstrap_ci"] is None
    assert result["bootstrap_ci_rerank"] is not None  # so với hybrid, không cần retriever đơn
    assert "[CI] Bỏ qua" in capsys.readouterr().out


def _write_gold(tmp_path, rows, encoding="utf-8"):
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    (tmp_path / "gold_dev.jsonl").write_text(text, encoding=encoding)


def test_load_gold_queries_follows_annotation_guide_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "GOLD_DIR", tmp_path)
    _write_gold(tmp_path, [
        {"id": "B01", "question": "Q1", "in_scope": True, "article": 21, "clause": 2},
        {"id": "B02", "question": "Q2", "in_scope": True, "article": 15, "clause": None},
        {"id": "B03", "question": "Q3", "in_scope": False, "article": None, "clause": None},
    ], encoding="utf-8-sig")  # có BOM

    queries = run_eval.load_gold_queries("dev")

    # Điều 15 không chia Khoản nên nhãn ở mức Điều; câu ngoài phạm vi bị tách ra.
    assert [q["relevant_id"] for q in queries] == ["dieu21_khoan2", "dieu15"]
    assert [q["id"] for q in queries] == ["B01", "B02"]


def test_load_gold_queries_raises_when_in_scope_question_has_no_source(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "GOLD_DIR", tmp_path)
    _write_gold(tmp_path, [{"id": "B01", "question": "Q1", "in_scope": True, "article": None, "clause": None}])
    with pytest.raises(ValueError):
        run_eval.load_gold_queries("dev")


def test_load_gold_queries_raises_when_file_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "GOLD_DIR", tmp_path)
    (tmp_path / "gold_dev.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        run_eval.load_gold_queries("dev")


def test_test_split_requires_explicit_rrf_k(monkeypatch):
    """Trên tập test, k của RRF phải truyền từ dev qua --rrf_k, không được tự chọn lại (§3.5c)."""
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--split", "domain_test", "--method", "hybrid"])
    monkeypatch.setattr(run_eval, "load_gold_queries", lambda split: [])
    monkeypatch.setattr(run_eval, "load_doc_titles", lambda corpus: {})
    monkeypatch.setattr(run_eval, "load_bm25", lambda corpus: object())
    monkeypatch.setattr(run_eval, "load_dense", lambda corpus: object())
    with pytest.raises(ValueError, match="--rrf_k"):
        run_eval.main()


def test_load_samsung_queries(tmp_path, monkeypatch):
    """Loads source IDs and both query-term and gold-overlap labels."""
    monkeypatch.setattr(run_eval, "GOLD_DIR", tmp_path)
    samsung_path = tmp_path / "samsung_queries.jsonl"
    item1 = {
        "id": "S01", "question": "Q1", "relevant_id": "chunk_01", "in_scope": True,
        "token_overlap_level": "brand_only", "query_latin_term_group": "brand_only",
    }
    item2 = {
        "id": "S09", "question": "Q2", "relevant_id": "chunk_01",
        "relevant_ids": ["chunk_01", "chunk_02"], "in_scope": True,
        "token_overlap_level": "brand_only", "query_latin_term_group": "technical_loanword",
    }
    samsung_path.write_text(json.dumps(item1) + "\n" + json.dumps(item2), encoding="utf-8")
    queries = run_eval.load_samsung_queries()
    assert len(queries) == 2
    assert queries[0]["id"] == "S01"
    assert queries[0]["relevant_id"] == "chunk_01"
    assert queries[1]["id"] == "S09"
    assert queries[1]["relevant_id"] == ["chunk_01", "chunk_02"]
    assert queries[1]["token_overlap_level"] == "brand_only"
    assert queries[1]["query_latin_term_group"] == "technical_loanword"


def test_load_samsung_queries_rejects_missing_relevant_id(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "GOLD_DIR", tmp_path)
    (tmp_path / "samsung_queries.jsonl").write_text(
        json.dumps({"id": "S01", "question": "Q1", "in_scope": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ít nhất một relevant_id"):
        run_eval.load_samsung_queries()


def test_validate_queries_against_index_success_with_fixed_corpus_ids():
    """Validates labels without relying on ignored local index artifacts."""
    queries = run_eval.load_samsung_queries()
    assert len(queries) == 27
    available_doc_ids = {
        "s24_samsung_galaxy_s24_128gb_device_specs_p001",
        "s24_samsung_galaxy_s24_128gb_device_specs_p002",
        "s24_samsung_galaxy_s24_128gb_device_specs_p003",
        "s24_samsung_galaxy_s24_128gb_device_specs_p004",
        "s24_samsung_galaxy_s24_128gb_device_specs_p005",
        "s24_samsung_galaxy_s24_specifications_p001_w0",
        "s24_samsung_galaxy_s24_specifications_p001_w1",
        "s24_samsung_galaxy_s24_specifications_p002",
        "s24_samsung_galaxy_s24_specifications_p003",
    }
    run_eval.validate_queries_against_index(queries, available_doc_ids, "samsung")


@pytest.mark.parametrize(
    ("relevant_id", "available_doc_ids"),
    [
        ("dieu1", {"dieu10_khoan1"}),
        ("", {"s24_chunk_01"}),
        ("missing", {"s24_chunk_01"}),
    ],
)
def test_validate_queries_against_index_rejects_invalid_ids(relevant_id, available_doc_ids):
    query = [{"id": "ERR01", "question": "Q?", "relevant_id": relevant_id}]
    with pytest.raises(ValueError, match="Lỗi toàn vẹn dữ liệu"):
        run_eval.validate_queries_against_index(query, available_doc_ids, "samsung")


def test_validate_queries_against_index_rejects_empty_index():
    query = [{"id": "S01", "relevant_id": "chunk_01"}]
    with pytest.raises(ValueError, match="Index 'samsung' rỗng"):
        run_eval.validate_queries_against_index(query, set(), "samsung")


def test_validate_queries_against_index_allows_explicit_child_chunk_ids():
    query = [{"id": "B01", "relevant_id": "dieu1_khoan2"}]
    run_eval.validate_queries_against_index(query, {"dieu1_khoan2_w0"}, "domain")


def test_random_retrieval_baseline_accounts_for_multiple_gold_chunks():
    queries = (
        [{"relevant_ids": ["chunk_1"]} for _ in range(19)]
        + [{"relevant_ids": ["chunk_1", "chunk_2"]} for _ in range(8)]
    )
    baseline = run_eval.random_retrieval_baseline(queries, 9, [1, 3, 5, 10])

    assert baseline["R@1"] == 0.144
    assert baseline["R@3"] == 0.4074
    assert baseline["R@5"] == 0.6379
    assert baseline["R@10"] == 1.0
    assert baseline["MRR@10"] == 0.3567


def test_samsung_stratification_covers_queries_and_rejects_unknown_labels():
    queries = [
        {"id": "S01", "token_overlap_level": "brand_only", "query_latin_term_group": "brand_only"},
        {"id": "S09", "token_overlap_level": "brand_only", "query_latin_term_group": "technical_loanword"},
    ]
    groups = run_eval.samsung_stratified_groups(queries)
    assert [len(group) for _, group in groups] == [1, 1]

    with pytest.raises(ValueError, match="thiếu query_latin_term_group"):
        run_eval.samsung_stratified_groups([queries[0], {"id": "S02", "token_overlap_level": "none"}])


def test_samsung_report_tables_are_rendered_from_json(tmp_path):
    report_path = tmp_path / "retrieval_samsung.md"
    report_path.write_text(
        "Before\n<!-- BEGIN GENERATED RESULTS -->\n<!-- END GENERATED RESULTS -->\nAfter\n",
        encoding="utf-8",
    )
    output = {
        "results": [{"method": "BM25", "R@1": 0.5, "R@3": 0.8, "R@5": 0.9,
                     "R@10": 1.0, "MRR@10": 0.6, "Latency (ms)": 1.2, "n_queries": 2}],
        "random_baseline": {"R@1": 0.1, "MRR@10": 0.3},
        "bootstrap_ci_detailed": {
            "dense_vs_bm25": {
                "R@1": {
                    "comparison": "Dense - BM25", "estimate": 0.1, "ci_low": -0.1,
                    "ci_high": 0.2, "seed": 42, "n_resamples": 10000,
                },
            },
        },
        "stratified_results": {},
        "stratified_bootstrap_ci": {},
    }

    run_eval.update_samsung_results_markdown(output, report_path)

    report = report_path.read_text(encoding="utf-8")
    assert "| BM25 | 0.5000 | 0.8000 | 0.9000 | 1.0000 | 0.6000 | 1.2 | 2 |" in report
    assert "| Dense - BM25 | R@1 | +0.1000 | [-0.1000, +0.2000] | 42 | 10000 |" in report
    assert report.startswith("Before\n") and report.endswith("After\n")


def test_domain_test_main_records_per_query_top20_and_wandb_run_id(monkeypatch, tmp_path):
    ids = [f"dieu{i}_khoan1" for i in range(1, 26)]
    queries = [
        {"id": "A16", "question": "q1", "relevant_id": "dieu22_khoan1", "answerable": True},
        {"id": "B06", "question": "q2", "relevant_id": "dieu5_khoan1", "answerable": True},
    ]
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(
        sys, "argv",
        ["run_eval.py", "--split", "domain_test", "--method", "all", "--rrf_k", "60",
         "--metrics_identical_to_wandb_run", "x29cp80g"],
    )
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "load_gold_queries", lambda split: queries)
    monkeypatch.setattr(run_eval, "load_doc_titles", lambda corpus: {"dieu5_khoan1": "tiêu đề"})
    monkeypatch.setattr(run_eval, "load_bm25", lambda corpus: FakeRetriever(ids))
    monkeypatch.setattr(run_eval, "load_dense", lambda corpus: FakeRetriever(ids[::-1]))

    run_eval.main()

    out = json.loads((tmp_path / "docs" / "results" / "retrieval_domain_test.json").read_text(encoding="utf-8"))
    assert out["wandb_run_id"] is None
    assert out["metrics_identical_to_wandb_run"] == "x29cp80g"
    assert "x29cp80g" in out["latency_note"]
    assert set(out["per_query"].keys()) == {
        "BM25", "Dense (BGE-M3)", "Hybrid RRF (k=60)", "Hybrid + Rerank Title (k=60)"
    }
    for method_records in out["per_query"].values():
        assert len(method_records) == 2
        assert method_records[0]["id"] == "A16"
        assert len(method_records[0]["top_20_ids"]) == 20
def test_load_viquad_test_queries_and_titles(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"
    raw_dir = tmp_path / "raw"
    (index_dir / "viquad_test").mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    (index_dir / "viquad_test" / "docid_to_text.json").write_text(
        json.dumps({"viquad_00000": "Đoạn train", "viquad_00001": "Đoạn validation"}),
        encoding="utf-8",
    )
    (raw_dir / "viquad_train.jsonl").write_text(
        json.dumps({"title": "Bài train", "context": "Đoạn train", "question": "Q0?", "answers": {"text": ["A0"]}}) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "viquad_validation.jsonl").write_text(
        json.dumps({"title": "Bài test", "context": "Đoạn validation", "question": "Q1?", "answers": {"text": ["A1"]}})
        + "\n"
        + json.dumps({"title": "Bài test", "context": "Đoạn validation", "question": "Q2?", "answers": {"text": []}})
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(run_eval, "INDEX_DIR", index_dir)
    monkeypatch.setattr(run_eval, "RAW_DIR", raw_dir)

    titles = run_eval.load_doc_titles("viquad_test")
    assert titles == {"viquad_00000": "Bài train", "viquad_00001": "Bài test"}

    queries = run_eval.load_viquad_test_queries()
    assert len(queries) == 1
    assert queries[0]["relevant_id"] == "viquad_00001"


def test_viquad_test_requires_explicit_rrf_k(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--split", "viquad_test", "--method", "hybrid"])
    monkeypatch.setattr(run_eval, "load_viquad_test_queries", lambda: [])
    monkeypatch.setattr(run_eval, "load_doc_titles", lambda corpus: {})
    monkeypatch.setattr(run_eval, "load_bm25", lambda corpus: object())
    monkeypatch.setattr(run_eval, "load_dense", lambda corpus: object())
    with pytest.raises(ValueError, match="--rrf_k"):
        run_eval.main()


