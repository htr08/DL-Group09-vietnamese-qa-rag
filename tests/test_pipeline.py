"""Unit test cho src/pipeline.py (chế độ sinh): nối truy hồi với sinh, không cần GPU."""
from src.pipeline import answer_question, answer_question_bm25_extractive, retrieve_contexts


class FakeRetriever:
    """Retriever giả trả về danh sách (doc_id, điểm) cố định."""

    def __init__(self, ranking):
        self.ranking = ranking

    def retrieve(self, query, top_k=10):
        return self.ranking[:top_k]


CHUNKS = {"a": "đoạn a", "b": "đoạn b", "c": "đoạn c"}
BM25 = FakeRetriever([("a", 3.0), ("b", 2.0), ("c", 1.0)])
DENSE = FakeRetriever([("b", 0.9), ("a", 0.8), ("c", 0.1)])


def test_retrieve_contexts_returns_top_k_with_text():
    contexts = retrieve_contexts(BM25, DENSE, CHUNKS, "câu hỏi", top_k=2)
    assert len(contexts) == 2
    # a và b đều đứng đầu một danh sách; RRF đồng điểm giữ thứ tự xuất hiện đầu tiên (Dense trước).
    assert [c["id"] for c in contexts] == ["b", "a"]
    assert [c["text"] for c in contexts] == ["đoạn b", "đoạn a"]
    assert contexts[0]["score"] >= contexts[1]["score"]


def test_answer_question_passes_numbered_contexts_and_returns_sources():
    seen = {}

    def fake_generate(messages, sampling):
        seen["user"] = messages[1]["content"]
        return "Trả lời [1]."

    result = answer_question(fake_generate, BM25, DENSE, CHUNKS, "câu hỏi", top_k=2)
    assert "[1] đoạn b" in seen["user"] and "[2] đoạn a" in seen["user"]
    assert result["answer"] == "Trả lời [1]."
    assert result["sources"] == ["b", "a"]  # nguồn [i+1] ứng với sources[i]
    assert result["retrieval_seconds"] >= 0 and not result["cjk"]


def test_answer_question_reports_invalid_citations():
    def fake_generate(messages, sampling):
        return "Theo [1] và [4]."

    result = answer_question(fake_generate, BM25, DENSE, CHUNKS, "câu hỏi", top_k=2)
    assert result["invalid_citations"] == [4]  # chỉ có hai đoạn nên [4] không hợp lệ


def test_answer_question_forwards_the_prompt_variant():
    seen = []

    def fake_generate(messages, sampling):
        seen.append(messages[0]["content"])
        return "Trả lời [1]."

    answer_question(fake_generate, BM25, DENSE, CHUNKS, "câu hỏi", top_k=2, prompt="unconstrained")
    answer_question(fake_generate, BM25, DENSE, CHUNKS, "câu hỏi", top_k=2)
    assert "chỉ trả lời dựa trên" not in seen[0].lower()
    assert "chỉ trả lời dựa trên" in seen[1].lower()


def test_bm25_extractive_uses_only_the_bm25_ranking():
    seen = {}

    def fake_extract(question, contexts):
        seen["question"], seen["ids"] = question, [c["id"] for c in contexts]
        return {"answer": "đoạn a", "seconds": 0.1}

    result = answer_question_bm25_extractive(fake_extract, BM25, CHUNKS, "câu hỏi", top_k=2)
    assert seen["ids"] == ["a", "b"]  # thứ hạng BM25, không trộn với dense
    assert result["sources"] == ["a", "b"] and result["retrieval_seconds"] >= 0
