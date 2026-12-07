"""Tái lập danh sách truy vấn trượt ở top-20 trên ViQuAD Dev (cấu hình cuối: Hybrid RRF k=15, không rerank).

Cách dùng:
    python scripts/analyze_retrieval_errors.py --rrf_k 15 --top_k 20 --sample_size 30 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.run_eval import (
    INDEX_DIR,
    RAW_DIR,
    SPLITS_DIR,
    load_bm25,
    load_dense,
    load_doc_titles,
    normalize_text,
)
from src.metrics import recall_at_k
from src.retrieval import hybrid_retrieve


def load_viquad_dev_queries_with_metadata() -> tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Tải 1.886 câu có đáp án của ViQuAD Dev kèm chỉ số `query_index` (0..1885) và `train_line_no`."""
    dev_titles_path = SPLITS_DIR / "viquad_dev_titles.txt"
    if not dev_titles_path.exists():
        raise FileNotFoundError(f"Thiếu {dev_titles_path}")
    dev_titles = {
        normalize_text(t)
        for t in dev_titles_path.read_text(encoding="utf-8").splitlines()
        if t.strip()
    }

    mapping_path = INDEX_DIR / "viquad" / "docid_to_text.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Thiếu {mapping_path}")
    docid_to_text: Dict[str, str] = json.loads(mapping_path.read_text(encoding="utf-8"))
    text_to_docid = {normalize_text(v): k for k, v in docid_to_text.items()}

    jsonl_path = RAW_DIR / "viquad_train.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Thiếu {jsonl_path}")

    queries: List[Dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            row = json.loads(line)
            title = normalize_text(row.get("title", ""))
            if title not in dev_titles:
                continue
            answers = row.get("answers", {})
            answer_texts = answers.get("text", [])
            if not (answer_texts and any(a.strip() for a in answer_texts)):
                continue
            ctx = normalize_text(row.get("context", ""))
            relevant_id = text_to_docid.get(ctx)
            if relevant_id is None:
                continue
            queries.append({
                "query_index": len(queries),
                "train_line_no": line_no,
                "question": normalize_text(row["question"]),
                "relevant_id": relevant_id,
                "gold_title": title,
                "answers": [a.strip() for a in answer_texts if a.strip()],
            })
    return queries, docid_to_text


def find_top_k_misses(
    queries: Sequence[Dict[str, Any]],
    bm25_retriever,
    dense_retriever,
    doc_titles: Dict[str, str],
    docid_to_text: Dict[str, str],
    top_k: int = 20,
    rrf_k: int = 15,
    do_rerank: bool = False,
) -> List[Dict[str, Any]]:
    """Tìm toàn bộ các câu trượt ở `top_k` với Hybrid RRF (mặc định không rerank theo cấu hình cuối)."""
    misses: List[Dict[str, Any]] = []
    titles_arg = doc_titles if do_rerank else None

    for q in queries:
        fused = hybrid_retrieve(
            bm25_retriever,
            dense_retriever,
            q["question"],
            top_k=top_k,
            rrf_k=rrf_k,
            doc_titles=titles_arg,
        )
        retrieved_ids = [did for did, _ in fused]
        if recall_at_k(retrieved_ids, q["relevant_id"], top_k) == 0.0:
            top1_id = retrieved_ids[0] if retrieved_ids else ""
            misses.append({
                "query_index": q["query_index"],
                "train_line_no": q.get("train_line_no"),
                "question": q["question"],
                "relevant_id": q["relevant_id"],
                "gold_title": q.get("gold_title", doc_titles.get(q["relevant_id"], "")),
                "top1_id": top1_id,
                "top1_title": doc_titles.get(top1_id, ""),
                "answers": q.get("answers", []),
                "gold_context": docid_to_text.get(q["relevant_id"], ""),
                "top1_context": docid_to_text.get(top1_id, ""),
            })
    return misses


def sample_misses(misses: Sequence[Dict[str, Any]], sample_size: int = 30, seed: int = 42) -> List[Dict[str, Any]]:
    """Lấy mẫu ngẫu nhiên không lặp theo `seed` để phân tích định tính."""
    if len(misses) <= sample_size:
        return list(misses)
    rng = random.Random(seed)
    return rng.sample(list(misses), sample_size)


def main():
    parser = argparse.ArgumentParser(description="Trích xuất câu trượt top-20 trên ViQuAD Dev.")
    parser.add_argument("--rrf_k", type=int, default=15)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--rerank", action="store_true", help="Mặc định tắt để khớp cấu hình cuối.")
    parser.add_argument("--sample_size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_misses", type=Path, default=ROOT / "docs" / "results" / "viquad_dev_top20_misses.jsonl")
    parser.add_argument("--out_sample", type=Path, default=ROOT / "docs" / "results" / "viquad_dev_30_error_sample.json")
    args = parser.parse_args()

    queries, docid_to_text = load_viquad_dev_queries_with_metadata()
    doc_titles = load_doc_titles("viquad")
    bm25_ret = load_bm25("viquad")
    dense_ret = load_dense("viquad")

    misses = find_top_k_misses(
        queries=queries,
        bm25_retriever=bm25_ret,
        dense_retriever=dense_ret,
        doc_titles=doc_titles,
        docid_to_text=docid_to_text,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        do_rerank=args.rerank,
    )
    sample = sample_misses(misses, sample_size=args.sample_size, seed=args.seed)

    args.out_misses.parent.mkdir(parents=True, exist_ok=True)
    with args.out_misses.open("w", encoding="utf-8", newline="\n") as f:
        for row in misses:
            # Lưu danh sách ID & metadata nhẹ để tái lập (không lưu toàn văn đoạn)
            light = {k: v for k, v in row.items() if k not in ("gold_context", "top1_context")}
            f.write(json.dumps(light, ensure_ascii=False) + "\n")

    sample_payload = {
        "split": "viquad_dev",
        "n_answerable_queries": len(queries),
        "index_note": "query_index đánh số từ 0..1885 trên 1.886 câu có đáp án của ViQuAD Dev; train_line_no là số dòng trong data/raw/viquad_train.jsonl.",
        "rrf_k": args.rrf_k,
        "rerank": args.rerank,
        "top_k": args.top_k,
        "n_misses": len(misses),
        "seed": args.seed,
        "sample_size": len(sample),
        "sample": sample,
    }
    args.out_sample.write_text(json.dumps(sample_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Tổng câu có đáp án: {len(queries)} | Trượt top-{args.top_k} (rerank={args.rerank}): {len(misses)} | Mẫu: {len(sample)}")


if __name__ == "__main__":
    main()
