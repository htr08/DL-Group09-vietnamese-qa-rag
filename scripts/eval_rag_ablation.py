"""Ablation số đoạn ngữ cảnh k ∈ {3, 5, 10} đưa vào LLM (Qwen2.5-7B-Instruct) trên tập dev.

Mục tiêu: phục vụ hạng mục Tuần 4 T2 trong Project Plan ("k ∈ {3, 5, 10} đưa vào LLM")
trên 30 câu `data/gold/gold_dev.jsonl` (27 trong phạm vi + 3 ngoài phạm vi) dùng
Hybrid RRF (mặc định rrf_k=60).

Cách dùng:
  # Kiểm tra pipeline trên CPU không cần GPU (dry-run với mock generate_fn):
  python scripts/eval_rag_ablation.py --dry-run

  # Chạy thật với Qwen2.5-7B-Instruct 4-bit trên GPU (Kaggle/Colab T4):
  python scripts/eval_rag_ablation.py --ks 3 5 10 --rrf-k 60
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.run_eval import INDEX_DIR, load_bm25, load_dense, load_doc_titles
from src.generate import REFUSAL_TEXT, load_model, make_generate_fn
from src.metrics import recall_at_k
from src.pipeline import answer_question
from src.qa_metrics import exact_match_score, f1_score
from src.tracking import git_commit_hash, init_run

GOLD_DEV_PATH = ROOT / "data" / "gold" / "gold_dev.jsonl"
DEFAULT_OUT_DIR = ROOT / "docs" / "results" / "rag_k_ablation"


def load_domain_dev(path: Path = GOLD_DEV_PATH, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Tải tập domain dev (30 câu: 27 in-scope, 3 out-of-scope); từ chối nếu lẫn dữ liệu test."""
    with path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"Tệp rỗng: {path}")
    for row in rows:
        if row.get("split") not in (None, "dev"):
            raise ValueError(f"Từ chối dòng không thuộc dev: {row.get('id')}")
    return rows[:limit] if limit is not None else rows


def load_domain_chunk_texts(index_dir: Path = INDEX_DIR) -> Dict[str, str]:
    """Đọc ánh xạ doc_id -> text từ data/index/domain/chunks_meta.json."""
    meta_path = index_dir / "domain" / "chunks_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {meta_path}. Chạy `python scripts/build_index.py --corpus domain` trước."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    return {str(item["id"]): item["text"] for item in meta}


def gold_relevant_id(row: Mapping[str, Any]) -> Optional[str]:
    """Quy đổi (article, clause) của gold_dev thành chunk ID chuẩn (dieuN_khoanM hoặc dieuN)."""
    if not row.get("in_scope") or row.get("article") is None:
        return None
    if row.get("clause") is None:
        return f"dieu{row['article']}"
    return f"dieu{row['article']}_khoan{row['clause']}"


def make_dry_run_generate_fn() -> Callable[[list[dict], dict], str]:
    """Hàm sinh giả lập để kiểm tra pipeline trên CPU không cần GPU."""
    def _mock_generate(messages: list[dict], sampling: dict) -> str:
        user_msg = messages[-1]["content"] if messages else ""
        if "NGỮ CẢNH:\n\n" in user_msg:
            return REFUSAL_TEXT
        return "[DRY-RUN] Câu trả lời giả lập [1]."
    return _mock_generate


def evaluate_for_k(
    k: int,
    rows: Sequence[Mapping[str, Any]],
    generate_fn: Callable[[list[dict], dict], str],
    bm25_retriever,
    dense_retriever,
    chunk_texts: Mapping[str, str],
    rrf_k: int = 60,
    doc_titles: Optional[Dict[str, str]] = None,
    max_retries: int = 2,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Chạy RAG cho một giá trị `top_k = k` trên danh sách câu hỏi và tổng hợp chỉ số."""
    items: List[Dict[str, Any]] = []
    in_ems: List[float] = []
    in_f1s: List[float] = []
    in_recalls: List[float] = []
    in_refusals: List[float] = []
    oos_refusals: List[float] = []
    cjk_flags: List[float] = []
    invalid_cite_counts: List[int] = []
    retrieval_secs: List[float] = []
    gen_secs: List[float] = []
    total_secs: List[float] = []

    for row in rows:
        question = unicodedata.normalize("NFC", row["question"])
        in_scope = bool(row.get("in_scope"))
        gold_answers = row.get("answers", [])
        rel_id = gold_relevant_id(row)

        res = answer_question(
            generate_fn=generate_fn,
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            chunk_texts=chunk_texts,
            question=question,
            top_k=k,
            rrf_k=rrf_k,
            doc_titles=doc_titles,
            max_retries=max_retries,
        )

        rec = recall_at_k(res["sources"], rel_id, k=k) if (in_scope and rel_id) else None
        em = exact_match_score(res["answer"], gold_answers) if (in_scope and gold_answers) else None
        f1 = f1_score(res["answer"], gold_answers) if (in_scope and gold_answers) else None
        total_sec = round(res["retrieval_seconds"] + res["seconds"], 3)

        if in_scope:
            if em is not None:
                in_ems.append(em)
            if f1 is not None:
                in_f1s.append(f1)
            if rec is not None:
                in_recalls.append(rec)
            in_refusals.append(1.0 if res["refusal"] else 0.0)
        else:
            oos_refusals.append(1.0 if res["refusal"] else 0.0)

        cjk_flags.append(1.0 if res["cjk"] else 0.0)
        invalid_cite_counts.append(len(res["invalid_citations"]))
        retrieval_secs.append(res["retrieval_seconds"])
        gen_secs.append(res["seconds"])
        total_secs.append(total_sec)

        items.append({
            "id": row.get("id"),
            "top_k": k,
            "in_scope": in_scope,
            "question": question,
            "gold_relevant_id": rel_id,
            "gold_answers": gold_answers,
            "sources": res["sources"],
            "retrieval_hit": rec,
            "answer": res["answer"],
            "refusal": res["refusal"],
            "cjk": res["cjk"],
            "attempts": res["attempts"],
            "invalid_citations": res["invalid_citations"],
            "em": em,
            "f1": f1,
            "retrieval_seconds": res["retrieval_seconds"],
            "generate_seconds": res["seconds"],
            "total_seconds": total_sec,
        })

    def _mean(vals: Sequence[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "top_k": k,
        "n_total": len(rows),
        "n_in_scope": len(in_refusals),
        "n_out_of_scope": len(oos_refusals),
        "retrieval_recall_in_scope": _mean(in_recalls),
        "em_in_scope": _mean(in_ems),
        "f1_in_scope": _mean(in_f1s),
        "false_refusal_rate": _mean(in_refusals),
        "correct_refusal_rate": _mean(oos_refusals),
        "cjk_rate": _mean(cjk_flags),
        "invalid_citation_queries": sum(1 for c in invalid_cite_counts if c > 0),
        "mean_retrieval_seconds": round(sum(retrieval_secs) / len(retrieval_secs), 3) if retrieval_secs else 0.0,
        "mean_generate_seconds": round(sum(gen_secs) / len(gen_secs), 3) if gen_secs else 0.0,
        "mean_total_seconds": round(sum(total_secs) / len(total_secs), 3) if total_secs else 0.0,
        "median_total_seconds": round(statistics.median(total_secs), 3) if total_secs else 0.0,
    }
    return summary, items


def format_markdown_table(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Sinh bảng Markdown tóm tắt kết quả ablation theo k."""
    lines = [
        "| top_k | R@k (in-scope) | EM (in-scope) | F1 (in-scope) | Từ chối sai | Từ chối đúng (OOS) | Lẫn CJK | Độ trễ TB (s) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        def _fmt(v):
            return f"{v:.4f}" if isinstance(v, float) else "N/A"
        lines.append(
            f"| {s['top_k']} "
            f"| {_fmt(s['retrieval_recall_in_scope'])} "
            f"| {_fmt(s['em_in_scope'])} "
            f"| {_fmt(s['f1_in_scope'])} "
            f"| {_fmt(s['false_refusal_rate'])} "
            f"| {_fmt(s['correct_refusal_rate'])} "
            f"| {_fmt(s['cjk_rate'])} "
            f"| {s['mean_total_seconds']:.3f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Ablation k ∈ {3, 5, 10} đưa vào LLM trên domain_dev.")
    parser.add_argument("--ks", nargs="+", type=int, default=[3, 5, 10], help="Các giá trị top_k đưa vào LLM.")
    parser.add_argument("--rrf-k", type=int, default=60, help="Hằng số RRF (mặc định 60 theo domain_dev).")
    parser.add_argument("--rerank", action="store_true", help="Bật rerank theo tiêu đề Điều.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Số token sinh tối đa mỗi câu.")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu để smoke test.")
    parser.add_argument("--dry-run", action="store_true", help="Dùng mock LLM để kiểm tra pipeline trên CPU.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục lưu kết quả.")
    parser.add_argument("--wandb", action="store_true", help="Log kết quả ablation lên W&B.")
    args = parser.parse_args()

    rows = load_domain_dev(limit=args.limit)
    print(f"Đã tải {len(rows)} câu từ {GOLD_DEV_PATH.name}")

    bm25_ret = load_bm25("domain")
    dense_ret = load_dense("domain")
    chunk_texts = load_domain_chunk_texts()
    doc_titles = load_doc_titles("domain") if args.rerank else None

    if args.dry_run:
        print("[DRY-RUN] Dùng hàm sinh giả lập, không nạp Qwen2.5-7B-Instruct.")
        generate_fn = make_dry_run_generate_fn()
    else:
        print("Đang nạp Qwen2.5-7B-Instruct (4-bit)...")
        model, tokenizer = load_model()
        generate_fn = make_generate_fn(model, tokenizer, max_new_tokens=args.max_new_tokens)

    summaries: List[Dict[str, Any]] = []
    all_items: List[Dict[str, Any]] = []
    for k in sorted(args.ks):
        print(f"\n--- Đánh giá RAG với top_k={k} (rrf_k={args.rrf_k}, rerank={args.rerank}) ---")
        summary, items = evaluate_for_k(
            k=k,
            rows=rows,
            generate_fn=generate_fn,
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            chunk_texts=chunk_texts,
            rrf_k=args.rrf_k,
            doc_titles=doc_titles,
        )
        summaries.append(summary)
        all_items.extend(items)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "split": "domain_dev",
        "commit_hash": git_commit_hash(),
        "dry_run": args.dry_run,
        "rrf_k": args.rrf_k,
        "rerank": args.rerank,
        "ks": sorted(args.ks),
        "summaries": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "items.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    md_table = format_markdown_table(summaries)
    md_doc = (
        "# Ablation số đoạn ngữ cảnh `k ∈ {3, 5, 10}` đưa vào LLM (domain_dev)\n\n"
        f"- **Commit:** `{summary_payload['commit_hash']}` | **rrf_k:** {args.rrf_k} | "
        f"**rerank:** {args.rerank} | **dry_run:** {args.dry_run}\n\n"
        f"{md_table}\n"
    )
    (args.output_dir / "summary.md").write_text(md_doc, encoding="utf-8")
    print(f"\n→ Đã lưu kết quả vào {args.output_dir}")
    print("\n" + md_table)

    if args.wandb and not args.dry_run:
        run_name = f"B_rag_k-ablation_rrf{args.rrf_k}"
        wb_run = init_run(
            name=run_name,
            job_type="ablation_rag_k",
            config={"split": "domain_dev", "rrf_k": args.rrf_k, "rerank": args.rerank, "ks": sorted(args.ks)},
        )
        for s in summaries:
            prefix = f"k{s['top_k']}"
            for key, val in s.items():
                if key != "top_k" and val is not None:
                    wb_run.summary[f"{prefix}/{key}"] = val
        wb_run.finish()


if __name__ == "__main__":
    main()
