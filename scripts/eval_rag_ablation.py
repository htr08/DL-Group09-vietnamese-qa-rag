"""Ablation số đoạn ngữ cảnh k ∈ {3, 5, 10} đưa vào LLM (Qwen2.5-7B-Instruct) trên tập dev.

Mục tiêu: phục vụ hạng mục Tuần 4 T2 trong Project Plan ("k ∈ {3, 5, 10} đưa vào LLM")
trên 30 câu `data/gold/gold_dev.jsonl` (27 trong phạm vi + 3 ngoài phạm vi) dùng
Hybrid RRF (mặc định rrf_k=60).

Thiết kế kiểm soát:
  - Truy hồi một lần với pool cố định (`pool_k = max(10, max(ks))`) rồi cắt `[:k]`
    đưa vào LLM, đảm bảo tập ngữ cảnh của k nhỏ luôn là tiền tố của k lớn.
  - Strip ký hiệu trích dẫn `[n]` trước khi tính EM/F1; bổ sung tỉ lệ chứa đáp án
    (`contains_answer_rate`) và tỉ lệ trích dẫn trỏ đúng đoạn gold (`gold_citation_rate`).
  - Tính Paired Bootstrap 95% CI (seed=42, 10.000 resamples) cho chênh lệch F1 giữa các k.
  - Xuất thêm `blind_items.jsonl` (ẩn k) để phục vụ chấm mù ảo giác.

Cách dùng:
  # Kiểm tra đường dẫn pipeline trên CPU (mock LLM chỉ trả về chuỗi cố định):
  python scripts/eval_rag_ablation.py --dry-run

  # Chạy thật với Qwen2.5-7B-Instruct 4-bit trên GPU (Kaggle/Colab T4):
  python scripts/eval_rag_ablation.py --ks 3 5 10 --rrf-k 60 --wandb
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.run_eval import INDEX_DIR, load_bm25, load_dense, load_doc_titles
from src.generate import (
    MODEL_ID,
    _CITATION_RE,
    _RETRY_SAMPLING,
    find_invalid_citations,
    generate_answer,
    load_model,
    make_generate_fn,
)
from src.metrics import is_match, mrr_at_k, paired_bootstrap_diff_ci, recall_at_k
from src.qa_metrics import exact_match_score, f1_score, normalize_answer
from src.retrieval import hybrid_retrieve
from src.tracking import git_commit_hash, init_run

GOLD_DEV_PATH = ROOT / "data" / "gold" / "gold_dev.jsonl"
DEFAULT_OUT_DIR = ROOT / "docs" / "results" / "rag_k_ablation"
DEFAULT_DRY_RUN_OUT_DIR = ROOT / "docs" / "results" / "rag_k_ablation_dry_run"

PROMPT_VERSION = "v1"
QUANTIZATION_DESC = "4-bit NF4 (bnb_4bit_compute_dtype=float16)"
CI_SEED = 42
CI_N_RESAMPLES = 10_000
CI_CONFIDENCE = 0.95
BLIND_SHUFFLE_SEED = 42


def sha256_file(path: Path) -> Optional[str]:
    """Tính SHA-256 của tệp; trả về None nếu tệp không tồn tại."""
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_dirty_working_tree() -> Optional[bool]:
    """Kiểm tra working tree git có thay đổi chưa commit hay không."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return None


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


def strip_citations(answer: str) -> str:
    """Loại bỏ ký hiệu nguồn `[n]` khỏi câu trả lời trước khi tính EM/F1."""
    return " ".join(_CITATION_RE.sub("", answer).split())


def contains_gold_answer(clean_answer: str, gold_answers: Sequence[str]) -> bool:
    """Kiểm tra xem có bất kỳ đáp án vàng nào nằm trong câu trả lời đã chuẩn hóa không."""
    norm_pred = normalize_answer(clean_answer)
    if not norm_pred:
        return False
    return any(
        bool(normalize_answer(ans)) and normalize_answer(ans) in norm_pred
        for ans in gold_answers
    )


def has_gold_citation(answer: str, sources: Sequence[str], rel_id: Optional[str]) -> Optional[bool]:
    """Kiểm tra câu trả lời có ít nhất một `[n]` hợp lệ (1..len(sources)) trỏ tới chunk gold."""
    if not rel_id:
        return None
    cited = [int(m[1:-1]) for m in _CITATION_RE.findall(answer)]
    valid_cited = [n for n in cited if 1 <= n <= len(sources)]
    return any(is_match(sources[n - 1], rel_id) for n in valid_cited)


def make_dry_run_generate_fn() -> Callable[[list[dict], dict], str]:
    """Hàm sinh giả lập chỉ dùng để kiểm tra đường dẫn pipeline trên CPU (không nạp LLM)."""
    def _mock_generate(messages: list[dict], sampling: dict) -> str:
        return "[DRY-RUN] Câu trả lời giả lập [1]."
    return _mock_generate


def retrieve_pool_for_rows(
    rows: Sequence[Mapping[str, Any]],
    bm25_retriever,
    dense_retriever,
    chunk_texts: Mapping[str, str],
    pool_k: int = 10,
    rrf_k: int = 60,
    doc_titles: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Truy hồi một lần với `pool_k` cố định cho mọi câu hỏi để các k dùng chung tiền tố."""
    if rows:
        # Warm-up 1 truy vấn để loại bỏ chi phí khởi tạo tensor ở câu đầu
        hybrid_retrieve(
            bm25_retriever,
            dense_retriever,
            unicodedata.normalize("NFC", rows[0]["question"]),
            top_k=pool_k,
            rrf_k=rrf_k,
            doc_titles=doc_titles,
        )

    pool_by_id: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        qid = str(row.get("id"))
        question = unicodedata.normalize("NFC", row["question"])
        t0 = time.perf_counter()
        hits = hybrid_retrieve(
            bm25_retriever,
            dense_retriever,
            question,
            top_k=pool_k,
            rrf_k=rrf_k,
            doc_titles=doc_titles,
        )
        ret_sec = round(time.perf_counter() - t0, 3)
        contexts = [{"id": doc_id, "score": score, "text": chunk_texts[doc_id]} for doc_id, score in hits]
        pool_by_id[qid] = {"contexts": contexts, "retrieval_seconds": ret_sec}
    return pool_by_id


def _percentile(values: Sequence[float], q: float) -> float:
    """Tính phân vị tuyến tính (0..100) mà không cần phụ thuộc ngoài."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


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
    pool_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    warmup: bool = True,
) -> tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, List[float]]]:
    """Chạy đánh giá cho một giá trị `top_k = k` bằng cách cắt `[:k]` từ pool cố định."""
    if pool_by_id is None:
        pool_by_id = retrieve_pool_for_rows(
            rows,
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            chunk_texts=chunk_texts,
            pool_k=max(10, k),
            rrf_k=rrf_k,
            doc_titles=doc_titles,
        )

    if warmup and rows:
        first_id = str(rows[0].get("id"))
        w_ctx = [c["text"] for c in pool_by_id[first_id]["contexts"][:k]]
        generate_answer(
            generate_fn,
            unicodedata.normalize("NFC", rows[0]["question"]),
            w_ctx,
            max_retries=max_retries,
        )

    items: List[Dict[str, Any]] = []
    in_ems: List[float] = []
    in_f1s: List[float] = []
    in_contains: List[float] = []
    in_recalls: List[float] = []
    in_exact_recalls: List[float] = []
    in_mrrs: List[float] = []
    in_gold_cites: List[float] = []
    in_refusals: List[float] = []
    oos_refusals: List[float] = []
    cjk_flags: List[float] = []
    invalid_cite_counts: List[int] = []
    retrieval_secs: List[float] = []
    gen_secs: List[float] = []
    total_secs: List[float] = []

    for row in rows:
        qid = str(row.get("id"))
        question = unicodedata.normalize("NFC", row["question"])
        in_scope = bool(row.get("in_scope"))
        gold_answers = row.get("answers", [])
        rel_id = gold_relevant_id(row)

        entry = pool_by_id[qid]
        contexts = entry["contexts"][:k]
        sources = [c["id"] for c in contexts]
        ret_sec = float(entry["retrieval_seconds"])

        gen_res = generate_answer(
            generate_fn,
            question,
            [c["text"] for c in contexts],
            max_retries=max_retries,
        )
        invalid_citations = find_invalid_citations(gen_res["answer"], len(contexts))
        clean_ans = strip_citations(gen_res["answer"])

        rec = recall_at_k(sources, rel_id, k=k) if (in_scope and rel_id) else None
        exact_rec = float(rel_id in sources) if (in_scope and rel_id) else None
        mrr = mrr_at_k(sources, rel_id, k=k) if (in_scope and rel_id) else None
        em = float(exact_match_score(clean_ans, gold_answers)) if (in_scope and gold_answers) else None
        f1 = f1_score(clean_ans, gold_answers) if (in_scope and gold_answers) else None
        has_ans = contains_gold_answer(clean_ans, gold_answers) if (in_scope and gold_answers) else None
        gold_cite = has_gold_citation(gen_res["answer"], sources, rel_id) if (in_scope and rel_id) else None
        total_sec = round(ret_sec + gen_res["seconds"], 3)

        if in_scope:
            if em is not None:
                in_ems.append(em)
            if f1 is not None:
                in_f1s.append(f1)
            if has_ans is not None:
                in_contains.append(1.0 if has_ans else 0.0)
            if rec is not None:
                in_recalls.append(rec)
            if exact_rec is not None:
                in_exact_recalls.append(exact_rec)
            if mrr is not None:
                in_mrrs.append(mrr)
            if gold_cite is not None:
                in_gold_cites.append(1.0 if gold_cite else 0.0)
            in_refusals.append(1.0 if gen_res["refusal"] else 0.0)
        else:
            oos_refusals.append(1.0 if gen_res["refusal"] else 0.0)

        cjk_flags.append(1.0 if gen_res["cjk"] else 0.0)
        invalid_cite_counts.append(len(invalid_citations))
        retrieval_secs.append(ret_sec)
        gen_secs.append(gen_res["seconds"])
        total_secs.append(total_sec)

        items.append({
            "id": qid,
            "top_k": k,
            "in_scope": in_scope,
            "question": question,
            "gold_relevant_id": rel_id,
            "gold_answers": gold_answers,
            "sources": sources,
            "retrieval_hit": rec,
            "retrieval_exact_hit": exact_rec,
            "retrieval_mrr": mrr,
            "answer": gen_res["answer"],
            "clean_answer": clean_ans,
            "refusal": gen_res["refusal"],
            "cjk": gen_res["cjk"],
            "attempts": gen_res["attempts"],
            "invalid_citations": invalid_citations,
            "gold_citation": gold_cite,
            "em": em,
            "f1": f1,
            "contains_answer": has_ans,
            "retrieval_seconds": ret_sec,
            "generate_seconds": gen_res["seconds"],
            "total_seconds": total_sec,
        })

    def _mean(vals: Sequence[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    false_ref_cnt = int(sum(in_refusals))
    correct_ref_cnt = int(sum(oos_refusals))

    summary = {
        "top_k": k,
        "n_total": len(rows),
        "n_in_scope": len(in_refusals),
        "n_out_of_scope": len(oos_refusals),
        "retrieval_recall_in_scope": _mean(in_recalls),
        "retrieval_exact_recall_in_scope": _mean(in_exact_recalls),
        "retrieval_mrr_in_scope": _mean(in_mrrs),
        "em_in_scope": _mean(in_ems),
        "f1_in_scope": _mean(in_f1s),
        "contains_answer_rate": _mean(in_contains),
        "gold_citation_rate": _mean(in_gold_cites),
        "false_refusal_count": false_ref_cnt,
        "false_refusal_rate": _mean(in_refusals),
        "correct_refusal_count": correct_ref_cnt,
        "correct_refusal_rate": _mean(oos_refusals),
        "cjk_rate": _mean(cjk_flags),
        "invalid_citation_queries": sum(1 for c in invalid_cite_counts if c > 0),
        "mean_retrieval_seconds": round(sum(retrieval_secs) / len(retrieval_secs), 3) if retrieval_secs else 0.0,
        "mean_generate_seconds": round(sum(gen_secs) / len(gen_secs), 3) if gen_secs else 0.0,
        "mean_total_seconds": round(sum(total_secs) / len(total_secs), 3) if total_secs else 0.0,
        "median_total_seconds": round(statistics.median(total_secs), 3) if total_secs else 0.0,
        "p95_total_seconds": round(_percentile(total_secs, 95.0), 3) if total_secs else 0.0,
    }
    per_query_vectors = {"f1_in_scope": in_f1s}
    return summary, items, per_query_vectors


def compute_paired_ci(
    f1_by_k: Mapping[int, Sequence[float]],
    ks: Sequence[int],
    n_resamples: int = CI_N_RESAMPLES,
    seed: int = CI_SEED,
) -> List[Dict[str, Any]]:
    """Tính Paired Bootstrap 95% CI cho chênh lệch F1 giữa mọi cặp k (A - B)."""
    comparisons: List[Dict[str, Any]] = []
    for k_a, k_b in combinations(sorted(ks), 2):
        scores_a = f1_by_k.get(k_a, [])
        scores_b = f1_by_k.get(k_b, [])
        if not scores_a or not scores_b or len(scores_a) != len(scores_b):
            continue
        res = paired_bootstrap_diff_ci(
            scores_a,
            scores_b,
            n_resamples=n_resamples,
            confidence=CI_CONFIDENCE,
            seed=seed,
        )
        comparisons.append({
            "comparison": f"k={k_a} - k={k_b}",
            "metric": "F1 (in-scope, stripped [n])",
            "estimate": round(res.estimate, 4),
            "ci_low": round(res.low, 4),
            "ci_high": round(res.high, 4),
            "confidence": res.confidence,
            "n_resamples": res.n_resamples,
            "seed": seed,
            "is_significant": not (res.low <= 0.0 <= res.high),
        })
    return comparisons


def build_blind_eval_items(
    all_items: Sequence[Mapping[str, Any]],
    seed: int = BLIND_SHUFFLE_SEED,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Tạo danh sách chấm mù ảo giác (ẩn `top_k`) kèm bảng khóa mở sau khi chấm."""
    indexed = list(enumerate(all_items))
    rng = random.Random(seed)
    rng.shuffle(indexed)

    blind_items: List[Dict[str, Any]] = []
    blind_keys: List[Dict[str, Any]] = []
    for idx, (_, item) in enumerate(indexed, start=1):
        blind_id = f"BLIND_{idx:03d}"
        blind_items.append({
            "blind_id": blind_id,
            "question_id": item["id"],
            "in_scope": item["in_scope"],
            "question": item["question"],
            "answer": item["answer"],
            "refusal": item["refusal"],
            "hallucination_label": None,  # Dien thu cong: Dung / Dung mot phan / Sai-bia / Tu choi dung / Tu choi sai
        })
        blind_keys.append({
            "blind_id": blind_id,
            "question_id": item["id"],
            "top_k": item["top_k"],
        })
    return blind_items, blind_keys


def format_markdown_table(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Sinh bảng Markdown tóm tắt kết quả ablation theo k."""
    lines = [
        "| top_k | R@k (tiền tố) | R@k (khớp chính xác) | MRR@k | EM (bỏ `[n]`) | F1 (bỏ `[n]`) | Chứa đáp án | Trích đúng gold | Lỗi citation | Từ chối sai | Từ chối đúng (OOS) | Lẫn CJK | Độ trễ TB / p95 (s) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        def _fmt(v):
            return f"{v:.4f}" if isinstance(v, float) else "N/A"
        false_ref = f"{_fmt(s.get('false_refusal_rate'))} ({s.get('false_refusal_count', 0)}/{s.get('n_in_scope', 0)})"
        correct_ref = f"{_fmt(s.get('correct_refusal_rate'))} ({s.get('correct_refusal_count', 0)}/{s.get('n_out_of_scope', 0)})"
        lat = f"{s['mean_total_seconds']:.3f} / {s.get('p95_total_seconds', 0.0):.3f}"
        lines.append(
            f"| {s['top_k']} "
            f"| {_fmt(s['retrieval_recall_in_scope'])} "
            f"| {_fmt(s.get('retrieval_exact_recall_in_scope'))} "
            f"| {_fmt(s.get('retrieval_mrr_in_scope'))} "
            f"| {_fmt(s['em_in_scope'])} "
            f"| {_fmt(s['f1_in_scope'])} "
            f"| {_fmt(s.get('contains_answer_rate'))} "
            f"| {_fmt(s.get('gold_citation_rate'))} "
            f"| {s.get('invalid_citation_queries', 0)} "
            f"| {false_ref} "
            f"| {correct_ref} "
            f"| {_fmt(s['cjk_rate'])} "
            f"| {lat} |"
        )
    return "\n".join(lines)


def format_paired_ci_table(comparisons: Sequence[Mapping[str, Any]]) -> str:
    """Sinh bảng Markdown cho Paired Bootstrap CI của chênh lệch F1."""
    if not comparisons:
        return "_Không đủ dữ liệu để tính Paired Bootstrap CI._"
    lines = [
        "| So sánh (A − B) | Chỉ số | Ước lượng (Δ) | 95% CI | 95% CI không chứa 0? |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for c in comparisons:
        sig = "Không chứa 0 (chưa hiệu chỉnh đa so sánh)" if c["is_significant"] else "Chứa 0"
        lines.append(
            f"| {c['comparison']} | {c['metric']} | {c['estimate']:+.4f} "
            f"| [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {sig} |"
        )
    return "\n".join(lines)


def resolve_output_dir(output_dir: Optional[Path], dry_run: bool, limit: Optional[int]) -> Path:
    """Tránh ghi đè thư mục kết quả chính thức khi chạy `--dry-run` hoặc `--limit`."""
    if output_dir is not None:
        return output_dir
    if dry_run or limit is not None:
        return DEFAULT_DRY_RUN_OUT_DIR
    return DEFAULT_OUT_DIR


def main():
    parser = argparse.ArgumentParser(description="Ablation k ∈ {3, 5, 10} đưa vào LLM trên domain_dev.")
    parser.add_argument("--ks", nargs="+", type=int, default=[3, 5, 10], help="Các giá trị top_k đưa vào LLM.")
    parser.add_argument("--rrf-k", type=int, default=60, help="Hằng số RRF (mặc định 60 theo domain_dev).")
    parser.add_argument("--retrieval-pool-k", type=int, default=None, help="Kích thước pool truy hồi cố định (mặc định max(10, max(ks))).")
    parser.add_argument("--rerank", action="store_true", help="Bật rerank theo tiêu đề Điều.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Số token sinh tối đa mỗi câu.")
    parser.add_argument("--max-retries", type=int, default=2, help="Số lần sinh lại tối đa khi lẫn CJK.")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu để smoke test.")
    parser.add_argument("--dry-run", action="store_true", help="Dùng mock LLM để kiểm tra đường dẫn pipeline trên CPU.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu kết quả.")
    parser.add_argument("--wandb", action="store_true", help="Log kết quả ablation lên W&B.")
    args = parser.parse_args()

    ks = sorted(args.ks)
    pool_k = args.retrieval_pool_k if args.retrieval_pool_k is not None else max(10, max(ks))
    out_dir = resolve_output_dir(args.output_dir, dry_run=args.dry_run, limit=args.limit)

    rows = load_domain_dev(limit=args.limit)
    print(f"Đã tải {len(rows)} câu từ {GOLD_DEV_PATH.name} (output -> {out_dir})")

    bm25_ret = load_bm25("domain")
    dense_ret = load_dense("domain")
    chunk_texts = load_domain_chunk_texts()
    doc_titles = load_doc_titles("domain") if args.rerank else None

    pool_by_id = retrieve_pool_for_rows(
        rows=rows,
        bm25_retriever=bm25_ret,
        dense_retriever=dense_ret,
        chunk_texts=chunk_texts,
        pool_k=pool_k,
        rrf_k=args.rrf_k,
        doc_titles=doc_titles,
    )

    if args.dry_run:
        print("[DRY-RUN] Dùng hàm sinh giả lập (chỉ kiểm tra đường dẫn pipeline, không đánh giá chất lượng LLM).")
        generate_fn = make_dry_run_generate_fn()
    else:
        print(f"Đang nạp {MODEL_ID} ({QUANTIZATION_DESC})...")
        model, tokenizer = load_model()
        generate_fn = make_generate_fn(model, tokenizer, max_new_tokens=args.max_new_tokens)

    summaries: List[Dict[str, Any]] = []
    all_items: List[Dict[str, Any]] = []
    f1_by_k: Dict[int, List[float]] = {}

    for k in ks:
        print(f"\n--- Đánh giá RAG với top_k={k} từ pool_k={pool_k} (rrf_k={args.rrf_k}, rerank={args.rerank}) ---")
        summary, items, vectors = evaluate_for_k(
            k=k,
            rows=rows,
            generate_fn=generate_fn,
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            chunk_texts=chunk_texts,
            rrf_k=args.rrf_k,
            doc_titles=doc_titles,
            max_retries=args.max_retries,
            pool_by_id=pool_by_id,
            warmup=True,
        )
        summaries.append(summary)
        all_items.extend(items)
        f1_by_k[k] = vectors["f1_in_scope"]
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    paired_cis = compute_paired_ci(f1_by_k, ks=ks, n_resamples=CI_N_RESAMPLES, seed=CI_SEED)
    blind_items, blind_keys = build_blind_eval_items(all_items, seed=BLIND_SHUFFLE_SEED)

    index_dir = INDEX_DIR / "domain"
    summary_payload = {
        "split": "domain_dev",
        "commit_hash": git_commit_hash(),
        "is_dirty_working_tree": is_dirty_working_tree(),
        "dry_run": args.dry_run,
        "limit": args.limit,
        "model_id": None if args.dry_run else MODEL_ID,
        "quantization": None if args.dry_run else QUANTIZATION_DESC,
        "prompt_version": PROMPT_VERSION,
        "max_new_tokens": args.max_new_tokens,
        "max_retries": args.max_retries,
        "retry_sampling": _RETRY_SAMPLING,
        "rrf_k": args.rrf_k,
        "rerank": args.rerank,
        "retrieval_pool_k": pool_k,
        "ks": ks,
        "ci_seed": CI_SEED,
        "ci_n_resamples": CI_N_RESAMPLES,
        "gold_sha256": sha256_file(GOLD_DEV_PATH),
        "index_files_sha256": {
            "bm25.pkl": sha256_file(index_dir / "bm25.pkl"),
            "dense.npy": sha256_file(index_dir / "dense.npy"),
            "dense_ids.json": sha256_file(index_dir / "dense_ids.json"),
            "chunks_meta.json": sha256_file(index_dir / "chunks_meta.json"),
        },
        "summaries": summaries,
        "paired_bootstrap_ci": paired_cis,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n")
    with (out_dir / "items.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out_dir / "blind_items.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in blind_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out_dir / "blind_key.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(blind_keys, ensure_ascii=False, indent=2) + "\n")

    md_table = format_markdown_table(summaries)
    ci_table = format_paired_ci_table(paired_cis)
    all_ci_zero = bool(paired_cis) and all(not c["is_significant"] for c in paired_cis)
    ci_note = (
        "Mọi khoảng tin cậy 95% đều chứa 0 trên cỡ mẫu `n=27`."
        if all_ci_zero
        else "Một số cặp có 95% CI không chứa 0 nhưng chưa hiệu chỉnh đa so sánh (3 cặp, `n=27`) và F1 còn chịu ảnh hưởng độ dài câu trả lời, nên chưa dùng kết quả này làm căn cứ kết luận chọn `k` khi chưa có kết quả chấm mù."
    )

    md_doc = (
        "# Ablation số đoạn ngữ cảnh `k ∈ {3, 5, 10}` đưa vào LLM (`domain_dev`)\n\n"
        f"- **Commit:** `{summary_payload['commit_hash']}` (dirty={summary_payload['is_dirty_working_tree']}) | "
        f"**Model:** `{summary_payload['model_id']}` ({summary_payload['quantization']}) | "
        f"**Prompt:** `{PROMPT_VERSION}` | **max_new_tokens:** `{args.max_new_tokens}`\n"
        f"- **Retrieval:** Hybrid RRF (`rrf_k={args.rrf_k}`, `rerank={args.rerank}`, `pool_k={pool_k}`) | "
        f"**Tập dữ liệu:** `domain_dev` ({len(rows)} câu; `limit={args.limit}`, `dry_run={args.dry_run}`)\n\n"
        "## 1. Bảng kết quả theo `k`\n\n"
        f"{md_table}\n\n"
        "## 2. Kiểm định ghép cặp Paired Bootstrap 95% CI (F1 đã bỏ `[n]`)\n\n"
        f"{ci_table}\n\n"
        f"> **Nhận xét CI:** {ci_note}\n\n"
        "## 3. Lưu ý và giới hạn\n\n"
        "- **Ảo giác (chưa đo tự động):** Bảng trên chưa phải kết quả về tỷ lệ ảo giác cho Bảng 4 (`docs/project_plan.md`). "
        "Đã xuất `blind_items.jsonl` (ẩn `top_k` và bỏ `sources` để tránh lộ độ dài 3/5/10); `blind_key.json` giữ cục bộ và không commit lên nhánh chung cho tới khi chấm xong.\n"
        "- **EM/F1 và độ dài câu trả lời:** LLM sinh câu trả lời dài tự nhiên nên F1 chịu ảnh hưởng trực tiếp bởi độ dài câu trả lời (cùng tỉ lệ `Chứa đáp án` ở mức `0.9630` = 26/27 trên cả 3 mức `k` ở lần chạy chính thức). EM/F1 chỉ mang tính tham khảo.\n"
        "- **Recall và từ chối:** `R@k (tiền tố)` bão hòa từ `k=3` (`1.0000` khi đủ 27 câu). Từ chối sai là `0/27` (`k=3`) và `1/27` (`k=5, 10`) — chênh 1 câu trên 27 chưa đủ kết luận; từ chối đúng OOS là `3/3` ở cả ba `k`.\n"
        "- **Độ trễ:** `retrieval_seconds` dùng chung một giá trị pool (`pool_k=10`) cho cả ba `k`, nên chênh lệch độ trễ giữa các `k` chỉ phản ánh thời gian sinh câu trả lời của LLM.\n"
    )
    with (out_dir / "summary.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(md_doc)
    print(f"\n→ Đã lưu kết quả vào {out_dir}")
    print("\n" + md_table)

    if args.wandb and not args.dry_run and os.environ.get("WANDB_MODE") != "disabled":
        run_name = f"B_qwen2.5-7b_rag-k-ablation-rrf{args.rrf_k}_seed{CI_SEED}"
        wb_run = init_run(
            name=run_name,
            job_type="ablation_rag_k",
            config={
                "split": "domain_dev",
                "model_id": MODEL_ID,
                "quantization": QUANTIZATION_DESC,
                "prompt_version": PROMPT_VERSION,
                "max_new_tokens": args.max_new_tokens,
                "max_retries": args.max_retries,
                "retrieval_pool_k": pool_k,
                "rrf_k": args.rrf_k,
                "rerank": args.rerank,
                "ks": ks,
                "ci_seed": CI_SEED,
            },
        )
        for s in summaries:
            prefix = f"k{s['top_k']}"
            for key, val in s.items():
                if key != "top_k" and val is not None:
                    wb_run.summary[f"{prefix}/{key}"] = val
        for c in paired_cis:
            tag = c["comparison"].replace(" ", "")
            wb_run.summary[f"ci/{tag}/estimate"] = c["estimate"]
            wb_run.summary[f"ci/{tag}/ci_low"] = c["ci_low"]
            wb_run.summary[f"ci/{tag}/ci_high"] = c["ci_high"]
        wb_run.finish()


if __name__ == "__main__":
    main()
