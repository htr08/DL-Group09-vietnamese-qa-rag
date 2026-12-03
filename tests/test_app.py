"""Unit test cho app/app.py (demo hai chế độ): không cần GPU; phần Gradio bỏ qua nếu thiếu gradio."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).resolve().parents[1] / "app" / "app.py")
demo_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_app)

CHUNKS = {"a": "Điều 1.\nNội dung đoạn a", "b": "Nội dung đoạn b"}


def test_format_generative_result_lists_numbered_sources():
    answer, sources = demo_app.format_result({"answer": "Trả lời [1].", "sources": ["a", "b"]}, CHUNKS)
    assert answer == "Trả lời [1]."
    assert "[1] `a`: Điều 1. Nội dung đoạn a" in sources and "[2] `b`" in sources


def test_format_extractive_result_shows_answer_chunk_and_refusal_state():
    result = {"answer": "Huế", "refusal": False, "source_id": "b", "score_diff": -3.0, "sources": ["a", "b"]}
    answer, sources = demo_app.format_result(result, CHUNKS)
    assert answer == "Huế" and "**b** (đoạn chứa câu trả lời" in sources and "-3.00" in sources
    refused = demo_app.format_result({**result, "refusal": True, "score_diff": 2.0}, CHUNKS)[1]
    assert "ứng viên tốt nhất bị từ chối" in refused


def test_format_handles_refusal_without_candidate_and_unknown_source():
    result = {"answer": "Không tìm thấy thông tin trong tài liệu.", "refusal": True, "source_id": None,
              "score_diff": None, "sources": ["zzz"]}
    answer, sources = demo_app.format_result(result, CHUNKS)
    assert answer.startswith("Không tìm thấy") and "[1] `zzz`" in sources
    assert demo_app.format_result({"answer": "", "sources": []}, CHUNKS) == ("(rỗng)", "(không có nguồn)")


def test_format_shows_latency_and_invalid_citation_warning():
    result = {"answer": "x [3]", "sources": ["a"], "invalid_citations": [3], "seconds": 2.0, "retrieval_seconds": 0.5}
    lines = demo_app.format_result(result, CHUNKS)[1].split("\n\n")
    assert lines[-2].startswith("Cảnh báo") and "[3]" in lines[-2]
    assert lines[-1] == "Thời gian: 2.50 s (truy hồi 0.50 s)"


def test_build_demo_constructs_with_both_modes():
    pytest.importorskip("gradio")
    fns = {demo_app.MODE_GENERATE: lambda q: {"answer": "g", "sources": []},
           demo_app.MODE_EXTRACT: lambda q: {"answer": "e", "sources": []}}
    assert demo_app.build_demo(fns, CHUNKS) is not None


def test_source_label_covers_chunk_id_forms():
    assert demo_app.source_label("dieu35_khoan1") == "Điều 35, khoản 1"
    assert demo_app.source_label("dieu15_intro") == "Điều 15 (đoạn mở đầu)"
    assert demo_app.source_label("dieu18") == "Điều 18"
    assert demo_app.source_label("dieu8_khoan1_diemdd_w1") == "Điều 8, khoản 1, điểm đ (phần 2)"
    assert demo_app.source_label("zzz") == "zzz"


def test_sources_highlight_accepted_span_and_escape_text():
    texts = {"dieu1_khoan1": "a < b: Huế."}
    result = {"answer": "Huế", "refusal": False, "source_id": "dieu1_khoan1", "span": [7, 10],
              "sources": ["dieu1_khoan1"]}
    shown = demo_app.render_sources({demo_app.MODE_EXTRACT: result}, texts)
    assert ">Huế</mark>." in shown and "a &lt; b: <mark" in shown and "Nguồn tham chiếu" in shown
    refused = demo_app.render_sources({demo_app.MODE_EXTRACT: {**result, "refusal": True}}, texts)
    assert "<mark>" not in refused and "không đủ căn cứ" in refused


def test_run_modes_runs_extractive_first_and_keeps_column_order():
    calls = []

    def make(name):
        def fn(question):
            calls.append(name)
            return {"answer": name, "sources": ["a"]}
        return fn

    fns = {demo_app.MODE_GENERATE: make("gen"), demo_app.MODE_EXTRACT: make("ext")}
    steps = list(demo_app.run_modes(fns, CHUNKS, "câu hỏi"))
    assert calls == ["ext", "gen"] and len(steps) == 3 and all(len(step) == 4 for step in steps)
    assert "Đang xử lý" in steps[1][0] and ">ext<" in steps[1][1]
    assert ">gen<" in steps[-1][0] and ">ext<" in steps[-1][1]
    empty = list(demo_app.run_modes(fns, CHUNKS, "  "))
    assert len(empty) == 1 and len(empty[0]) == 4 and calls == ["ext", "gen"]
