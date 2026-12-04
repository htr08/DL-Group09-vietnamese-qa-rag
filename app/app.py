"""Demo Gradio với hai chế độ trả lời đặt cạnh nhau: sinh và trích xuất.

Chạy trên máy có GPU (Kaggle T4), từ thư mục gốc của repo:
    python app/app.py --checkpoint <thư_mục best_model> --vncorenlp data/raw/vncorenlp [--share]
Cần trước đó: `python scripts/build_index.py --corpus domain` (index BM25 và dense) và VnCoreNLP
(`py_vncorenlp.download_model`, cần Java). `--no-llm` bỏ Qwen, chỉ giữ chế độ trích xuất.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, Iterator, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODE_GENERATE = "Sinh bằng LLM (Qwen2.5-7B)"
MODE_EXTRACT = "Trích xuất (PhoBERT)"
SNIPPET_CHARS = 200

TITLE = "Hỏi đáp Quy chế đào tạo đại học ĐHQGHN"
DESCRIPTION = (
    "Hệ thống trả lời câu hỏi dựa trên Quy chế đào tạo đại học của Đại học Quốc gia Hà Nội, "
    "ban hành kèm Quyết định 5115/QĐ-ĐHQGHN ngày 25/12/2014. "
    "Mỗi câu trả lời đi kèm các Điều, khoản được tra cứu để đối chiếu."
)
# Câu hỏi của tập dev (không dùng tập test); câu cuối nằm ngoài phạm vi văn bản.
EXAMPLES = (
    "Việc rút bớt học phần đã đăng ký chỉ được chấp nhận trong thời hạn bao lâu kể từ đầu học kỳ chính?",
    "Sinh viên hoàn thành đủ yêu cầu của hai chương trình học song song thì nhận bao nhiêu văn bằng?",
    "Để được học thêm chương trình thứ hai, điểm trung bình chung các học phần từ đầu khóa phải đạt tối thiểu bao nhiêu?",
    "Bằng đại học của sinh viên học ở trường thành viên do ai ký?",
    "Sinh viên muốn xin phúc khảo bài thi cuối kỳ thì làm thủ tục như thế nào?",
)
_CHUNK_ID_RE = re.compile(r"dieu(\d+)(?:_(?:khoan(\d+)|(intro)))?(?:_diem([a-z]+))?(?:_w(\d+))?")
_BOX = "border:1px solid var(--border-color-primary);border-radius:8px;padding:12px 14px;margin-bottom:8px"


def format_result(result: dict, chunk_texts: Mapping[str, str]) -> tuple[str, str]:
    """Đổi kết quả của `answer_question` hoặc `answer_question_extractive` thành (câu trả lời, nguồn)."""
    answer = result["answer"] or "(rỗng)"
    lines = []
    if result.get("source_id"):  # chế độ trích xuất: đoạn chứa câu trả lời
        verdict = "ứng viên tốt nhất bị từ chối" if result["refusal"] else "đoạn chứa câu trả lời"
        lines.append(f"**{result['source_id']}** ({verdict}, điểm chênh `{result['score_diff']:.2f}`)")
    for rank, source_id in enumerate(result.get("sources", []), start=1):
        snippet = " ".join(chunk_texts.get(source_id, "").split())[:SNIPPET_CHARS]
        lines.append(f"[{rank}] `{source_id}`: {snippet}")
    if result.get("invalid_citations"):
        lines.append(f"Cảnh báo: câu trả lời trích dẫn nguồn không có trong danh sách: {result['invalid_citations']}")
    seconds = (result.get("retrieval_seconds") or 0) + (result.get("seconds") or 0)
    if seconds:
        lines.append(f"Thời gian: {seconds:.2f} s (truy hồi {result.get('retrieval_seconds') or 0:.2f} s)")
    return answer, "\n\n".join(lines) or "(không có nguồn)"


def source_label(chunk_id: str) -> str:
    """Đổi mã đoạn của `chunk_quy_che` thành tên đọc được, ví dụ `dieu35_khoan1` thành "Điều 35, khoản 1"."""
    match = _CHUNK_ID_RE.fullmatch(chunk_id)
    if not match:
        return chunk_id
    article, clause, intro, point, window = match.groups()
    label = f"Điều {article}"
    if clause:
        label += f", khoản {clause}"
    if point:
        label += f", điểm {'đ' if point == 'dd' else point}"
    if intro:
        label += " (đoạn mở đầu)"
    if window is not None:
        label += f" (phần {int(window) + 1})"
    return label


def render_answer(title: str, result: Optional[dict]) -> str:
    """Ô trả lời của một chế độ; `result=None` là đang xử lý."""
    heading = f"<h3 style='margin:0 0 8px'>{html.escape(title)}</h3>"
    if result is None:
        return f"<div style='{_BOX}'>{heading}<em>Đang xử lý…</em></div>"
    answer = html.escape(result.get("answer") or "(rỗng)")
    style = _BOX
    if result.get("refusal"):
        style += ";border-left:5px solid #d97706;background:rgba(217,119,6,0.10)"
        body = f"<strong>Không đủ căn cứ để trả lời</strong><div>{answer}</div>"
    else:
        body = f"<div style='white-space:pre-wrap'>{answer}</div>"
    if result.get("invalid_citations"):
        numbers = html.escape(", ".join(str(n) for n in result["invalid_citations"]))
        body += f"<div style='margin-top:8px'>Cảnh báo: số nguồn không có trong danh sách: {numbers}</div>"
    return f"<div style='{style}'>{heading}{body}</div>"


def render_sources(results: Mapping[str, dict], chunk_texts: Mapping[str, str]) -> str:
    """Danh sách đoạn tra cứu, mỗi đoạn mở/thu được; tô sáng khoảng trích xuất nếu được chấp nhận."""
    if not results:
        return ""
    sources = next(iter(results.values())).get("sources", [])  # các chế độ dùng chung kết quả truy hồi
    if not sources:
        return "<em>Không có đoạn nào được tra cứu.</em>"
    refused = all(r.get("refusal") for r in results.values())
    title = "Các đoạn đã tra cứu (không đủ căn cứ trả lời)" if refused else "Nguồn tham chiếu"
    spans = {r["source_id"]: r["span"] for r in results.values()
             if not r.get("refusal") and r.get("source_id") and r.get("span")}
    blocks = [f"<h3>{title}</h3>"]
    for rank, source_id in enumerate(sources, start=1):
        text = chunk_texts.get(source_id, "")
        label = f"[{rank}] {html.escape(source_label(source_id))}"
        opened = ""
        if source_id in spans:
            start, end = spans[source_id]
            body = f"{html.escape(text[:start])}<mark style='background:#fde047;color:#111'>{html.escape(text[start:end])}</mark>{html.escape(text[end:])}"
            label += " (chứa đoạn trích)"
            opened = " open"
        else:
            body = html.escape(text)
        blocks.append(
            f"<details style='{_BOX}'{opened}><summary style='cursor:pointer'>{label}</summary>"
            f"<div style='white-space:pre-wrap;margin-top:8px'>{body}</div></details>"
        )
    return "".join(blocks)


def render_details(results: Mapping[str, dict]) -> str:
    """Thời gian, mã đoạn và điểm của từng chế độ (phần kỹ thuật, thu gọn mặc định)."""
    blocks = []
    for mode, result in results.items():
        retrieval = result.get("retrieval_seconds") or 0
        rows = [f"Thời gian: {retrieval + (result.get('seconds') or 0):.2f} s (truy hồi {retrieval:.2f} s)",
                f"Mã đoạn: {', '.join(result.get('sources', []))}"]
        if result.get("score_diff") is not None:
            verdict = "bị từ chối" if result.get("refusal") else "được chấp nhận"
            rows.append(f"Ứng viên tốt nhất: {result.get('source_id')} ({verdict}), "
                        f"điểm chênh {result['score_diff']:.2f}")
        items = "".join(f"<li>{html.escape(row)}</li>" for row in rows)
        blocks.append(f"<strong>{html.escape(mode)}</strong><ul>{items}</ul>")
    return "".join(blocks)


def run_modes(
    answer_fns: Dict[str, Callable[[str], dict]], chunk_texts: Mapping[str, str], question: str
) -> Iterator[list]:
    """Chạy mọi chế độ cho một câu hỏi, trả kết quả dần.

    Mỗi lần yield gồm một ô trả lời cho từng chế độ (theo thứ tự của `answer_fns`), rồi phần nguồn
    và phần chi tiết. Chế độ trích xuất chạy trước vì nhanh hơn chế độ sinh.
    """
    if not question.strip():
        yield ["<em>Chưa nhập câu hỏi.</em>"] + [""] * (len(answer_fns) + 1)
        return
    results: Dict[str, dict] = {}

    def snapshot() -> list:
        ordered = {mode: results[mode] for mode in answer_fns if mode in results}
        return ([render_answer(mode, results.get(mode)) for mode in answer_fns]
                + [render_sources(ordered, chunk_texts), render_details(ordered)])

    yield snapshot()
    for mode in sorted(answer_fns, key=lambda m: m != MODE_EXTRACT):
        results[mode] = answer_fns[mode](question)
        yield snapshot()


def build_demo(answer_fns: Dict[str, Callable[[str], dict]], chunk_texts: Mapping[str, str]):
    """Giao diện Gradio; `answer_fns` ánh xạ tên chế độ sang hàm (câu hỏi) -> kết quả."""
    import gradio as gr

    def respond(question: str):
        yield from run_modes(answer_fns, chunk_texts, question)

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")
        question = gr.Textbox(label="Câu hỏi", placeholder="Nội dung câu hỏi về quy chế đào tạo", lines=2)
        button = gr.Button("Trả lời", variant="primary")
        # Câu mẫu là nút thường: gr.Examples của Gradio 6.17.3 gây lỗi JavaScript khi tải trang có kèm ô kết quả.
        gr.Markdown("Câu hỏi mẫu")
        with gr.Row():
            example_buttons = [gr.Button(example, size="sm", min_width=280) for example in EXAMPLES]
        with gr.Row():
            answers = [gr.HTML() for _ in answer_fns]
        sources = gr.HTML()
        with gr.Accordion("Chi tiết kỹ thuật", open=False):
            details = gr.HTML()
        outputs = [*answers, sources, details]
        for example, example_button in zip(EXAMPLES, example_buttons):  # bấm câu mẫu là chạy luôn
            example_button.click(lambda text=example: text, None, question).then(respond, question, outputs)
        button.click(respond, question, outputs)
        question.submit(respond, question, outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="thư mục best_model của PhoBERT")
    parser.add_argument("--vncorenlp", type=Path, default=ROOT / "data/raw/vncorenlp")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--null-threshold", type=float, default=0.0, help="ngưỡng từ chối của chế độ trích xuất")
    parser.add_argument("--no-llm", action="store_true", help="không nạp Qwen")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    from src.extractive import CHECKPOINT_FILES, load_extractive_reader, make_extract_fn
    from src.pipeline import answer_question, answer_question_extractive

    for name in CHECKPOINT_FILES:  # báo lỗi trước khi tốn thời gian nạp BGE-M3
        if not (args.checkpoint / name).is_file():
            parser.error(f"checkpoint thiếu {name}: {args.checkpoint}")
    from scripts.run_eval import load_bm25, load_dense

    bm25, dense = load_bm25("domain"), load_dense("domain")
    meta_path = ROOT / "data" / "index" / "domain" / "chunks_meta.json"
    chunk_texts = {item["id"]: item["text"] for item in json.loads(meta_path.read_text(encoding="utf-8"))}
    retrieval = dict(top_k=args.top_k, rrf_k=args.rrf_k)

    reader = load_extractive_reader(args.checkpoint, args.vncorenlp)
    extract_fn = make_extract_fn(reader, null_threshold=args.null_threshold)
    answer_fns = {
        MODE_EXTRACT: lambda q: answer_question_extractive(extract_fn, bm25, dense, chunk_texts, q, **retrieval)
    }
    if not args.no_llm:
        from src.generate import load_model, make_generate_fn

        model, tokenizer = load_model()
        generate_fn = make_generate_fn(model, tokenizer)
        answer_fns = {
            MODE_GENERATE: lambda q: answer_question(generate_fn, bm25, dense, chunk_texts, q, **retrieval),
            **answer_fns,
        }
    build_demo(answer_fns, chunk_texts).launch(share=args.share)


if __name__ == "__main__":
    main()
