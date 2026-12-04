"""Unit test cho phần không cần GPU của src/generate.py: prompt, CJK, từ chối, sinh lại."""
import pytest

from src.generate import REFUSAL_TEXT, SYSTEM_PROMPT, SYSTEM_PROMPT_UNCONSTRAINED, SYSTEM_PROMPTS, build_messages, find_invalid_citations, generate_answer, has_cjk, is_refusal


def test_build_messages_numbers_contexts_from_one():
    messages = build_messages("Học kỳ chính là gì?", ["đoạn thứ nhất", "đoạn thứ hai"])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    user = messages[1]["content"]
    assert "[1] đoạn thứ nhất" in user and "[2] đoạn thứ hai" in user
    assert user.endswith("CÂU HỎI: Học kỳ chính là gì?")
    assert user.index("[1]") < user.index("[2]") < user.index("CÂU HỎI")


def test_system_prompt_contains_refusal_sentence():
    assert REFUSAL_TEXT in SYSTEM_PROMPT


def test_has_cjk_detects_han_kana_hangul_but_not_vietnamese():
    assert has_cjk("Sinh viên 学生 phải đóng học phí")
    assert has_cjk("ありがとう")
    assert has_cjk("안녕")
    # Dấu câu toàn chiều rộng cũng được tính, vì thường xuất hiện khi Qwen chuyển sang tiếng Trung.
    assert has_cjk("Sinh viên phải đóng học phí，theo quy định。")
    assert not has_cjk("Sinh viên được rút bớt học phần trong 2 tuần.")


def test_is_refusal_ignores_case_and_unicode_form():
    assert is_refusal(REFUSAL_TEXT)
    assert is_refusal("KHÔNG TÌM THẤY THÔNG TIN trong tài liệu.")
    # Dạng NFD (dấu tách rời) vẫn được nhận diện.
    import unicodedata
    assert is_refusal(unicodedata.normalize("NFD", REFUSAL_TEXT))
    assert not is_refusal("Sinh viên được rút bớt học phần trong 2 tuần [1].")


def test_is_refusal_requires_the_fixed_sentence_only():
    # Số nguồn và dấu câu cuối không làm đổi kết quả.
    assert is_refusal(REFUSAL_TEXT + " [1]")
    # Câu vừa từ chối một phần vừa nêu thông tin không tính là từ chối.
    assert not is_refusal("Không tìm thấy thông tin về mức phạt, nhưng theo [1] sinh viên bị trừ 25% điểm.")
    assert not is_refusal("Sinh viên bị trừ 25% điểm [1]. Không tìm thấy thông tin trong tài liệu.")


def _scripted(outputs):
    """generate_fn giả: trả lần lượt các chuỗi trong `outputs`, ghi lại tham số lấy mẫu."""
    calls = []

    def fn(messages, sampling):
        calls.append(sampling)
        return outputs[len(calls) - 1]

    return fn, calls


def test_generate_answer_no_retry_when_clean():
    fn, calls = _scripted(["Trả lời sạch [1]."])
    result = generate_answer(fn, "câu hỏi", ["đoạn"])
    assert result["answer"] == "Trả lời sạch [1]."
    assert result["attempts"] == 1 and not result["cjk"] and not result["refusal"]
    assert calls == [{}]  # lần đầu dùng greedy (không tham số lấy mẫu)


def test_generate_answer_retries_with_sampling_after_cjk():
    fn, calls = _scripted(["Câu trả lời 学生", "Câu trả lời sạch."])
    result = generate_answer(fn, "câu hỏi", ["đoạn"])
    assert result["answer"] == "Câu trả lời sạch."
    assert result["attempts"] == 2 and not result["cjk"]
    assert calls[0] == {} and calls[1]["do_sample"] is True


def test_generate_answer_flags_cjk_when_retries_exhausted():
    fn, calls = _scripted(["学生 một", "学生 hai", "学生 ba"])
    result = generate_answer(fn, "câu hỏi", ["đoạn"], max_retries=2)
    assert len(calls) == 3  # 1 lần đầu + 2 lần sinh lại
    assert result["attempts"] == 3 and result["cjk"] is True
    assert result["answer"] == "学生 ba"


def test_generate_answer_marks_refusal():
    fn, _ = _scripted([REFUSAL_TEXT])
    assert generate_answer(fn, "câu hỏi", ["đoạn"])["refusal"] is True


def test_generate_answer_returns_refusal_without_calling_model_when_no_contexts():
    fn, calls = _scripted([])
    result = generate_answer(fn, "câu hỏi", [])
    assert calls == []  # không gọi mô hình
    assert result["answer"] == REFUSAL_TEXT
    assert result["refusal"] is True and result["attempts"] == 0 and result["cjk"] is False


def test_generate_answer_refuses_when_all_contexts_are_blank():
    fn, calls = _scripted([])
    result = generate_answer(fn, "câu hỏi", ["", "  \n"])
    assert calls == [] and result["answer"] == REFUSAL_TEXT and result["attempts"] == 0


def test_generate_answer_still_calls_model_when_some_context_is_blank():
    fn, calls = _scripted(["Trả lời [2]."])
    result = generate_answer(fn, "câu hỏi", ["", "đoạn có nội dung"])
    assert len(calls) == 1 and result["answer"] == "Trả lời [2]."  # giữ nguyên số thứ tự nguồn


def test_find_invalid_citations_flags_numbers_outside_context_range():
    assert find_invalid_citations("Theo [1] và [2].", 2) == []
    assert find_invalid_citations("Theo [3], [1], [3] và [0].", 2) == [0, 3]
    assert find_invalid_citations(REFUSAL_TEXT, 0) == []
    assert find_invalid_citations("Theo [1].", 0) == [1]


def test_default_prompt_is_the_constrained_v1_prompt():
    assert SYSTEM_PROMPTS["constrained"] == SYSTEM_PROMPT
    assert build_messages("q", ["c"])[0]["content"] == SYSTEM_PROMPT


def test_unconstrained_prompt_drops_only_the_context_constraint_and_refusal():
    unconstrained = build_messages("q", ["c"], prompt="unconstrained")[0]["content"]
    assert unconstrained == SYSTEM_PROMPT_UNCONSTRAINED
    assert REFUSAL_TEXT not in unconstrained and "NGỮ CẢNH" not in unconstrained
    # Các yêu cầu còn lại giữ nguyên để hai biến thể chỉ khác ràng buộc ngữ cảnh.
    for kept in ("tiếng Việt", "chỉ dùng chữ Latinh", "[1]"):
        assert kept in unconstrained and kept in SYSTEM_PROMPT
    # Lời nhắn người dùng (ngữ cảnh và câu hỏi) giống hệt giữa hai biến thể.
    assert build_messages("q", ["c"], prompt="unconstrained")[1] == build_messages("q", ["c"])[1]


def test_build_messages_rejects_unknown_prompt():
    with pytest.raises(ValueError):
        build_messages("q", ["c"], prompt="khong_co")


def test_generate_answer_uses_the_selected_prompt():
    seen = []

    def fake_generate(messages, sampling):
        seen.append(messages[0]["content"])
        return "Trả lời [1]."

    generate_answer(fake_generate, "q", ["c"], prompt="unconstrained")
    generate_answer(fake_generate, "q", ["c"])
    assert seen == [SYSTEM_PROMPT_UNCONSTRAINED, SYSTEM_PROMPT]


def test_load_model_pins_revision_only_for_default_model(monkeypatch):
    import sys
    import types

    from src import generate

    seen = []

    class Auto:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen.append((model_id, kwargs["revision"]))
            return types.SimpleNamespace(eval=lambda: None)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="f16"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=Auto, AutoTokenizer=Auto, BitsAndBytesConfig=lambda **kw: None))
    generate.load_model()
    generate.load_model("khac/model")
    assert seen == [(generate.MODEL_ID, generate.MODEL_REVISION)] * 2 + [("khac/model", None)] * 2
