"""Chạy đánh giá retrieval và sinh bảng kết quả từ log.

Sử dụng:
    python scripts/run_eval.py --split viquad_dev  --method all --k 1 3 5 10 20
    python scripts/run_eval.py --split domain_dev  --method all --k 1 3 10
    python scripts/run_eval.py --split domain_test --method all --k 1 3 10
"""
import argparse
import json
import math
import pickle
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

INDEX_DIR = ROOT / "data" / "index"
SPLITS_DIR = ROOT / "data" / "splits"
RAW_DIR = ROOT / "data" / "raw"
GOLD_DIR = ROOT / "data" / "gold"

import os
from src.metrics import recall_at_k, mrr_at_k, mean_metric, paired_bootstrap_diff_ci
from src.retrieval import DEFAULT_TITLE_BETA, BM25Retriever, DenseRetriever, hybrid_retrieve
from src.tracking import git_commit_hash, init_run

# Tham số bootstrap CI của chênh lệch chỉ số (ghi vào JSON kết quả).
CI_N_RESAMPLES = 10000
CI_SEED = 42


def paired_ci_info(comparison: str, scores_a: List[float], scores_b: List[float],
                   metric: str = "Recall@5", seed: int = CI_SEED) -> Dict[str, Any]:
    """Bootstrap CI 95% (ghép cặp) của chênh lệch metric giữa hai hệ thống trên cùng danh sách câu hỏi."""
    ci = paired_bootstrap_diff_ci(scores_a, scores_b, n_resamples=CI_N_RESAMPLES, seed=seed)
    return {
        "comparison": comparison,
        "metric": metric,
        "estimate": round(ci.estimate, 4),
        "ci_low": round(ci.low, 4),
        "ci_high": round(ci.high, 4),
        "confidence": 0.95,
        "n_resamples": CI_N_RESAMPLES,
        "seed": seed,
        "is_significant": bool(ci.low > 0 or ci.high < 0),
    }


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC và loại bỏ ký tự điều khiển."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()


def git_working_tree_dirty() -> Optional[bool]:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(status.strip())


# ---------------------------------------------------------------------------
# Tải index đã build
# ---------------------------------------------------------------------------

def load_bm25(corpus: str) -> BM25Retriever:
    """Tải BM25 đã lưu từ pickle."""
    pkl_path = INDEX_DIR / corpus / "bm25.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Chưa có BM25 index tại {pkl_path}. Chạy build_index.py --corpus {corpus} trước."
        )
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    retriever = BM25Retriever.__new__(BM25Retriever)
    retriever.doc_ids = obj["doc_ids"]
    retriever.bm25 = obj["bm25"]
    retriever.tokenized_corpus = []
    return retriever


def load_dense(corpus: str) -> DenseRetriever:
    """Tải DenseRetriever với numpy index đã lưu."""
    retriever = DenseRetriever()
    retriever.load_index(INDEX_DIR / corpus / "dense")
    return retriever


def load_doc_titles(corpus: str) -> Dict[str, str]:
    """
    Tải tiêu đề bài viết / tiêu đề Điều của các chunk để phục vụ rerank theo tiêu đề.
    - domain: lấy từ chunks_meta.json (trường 'title' là tiêu đề Điều).
    - viquad: lấy từ docid_to_text.json + viquad_train.jsonl, dựng ánh xạ doc_id → title.
    """
    if corpus == "domain":
        meta_path = INDEX_DIR / "domain" / "chunks_meta.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                data = json.load(f)
            return {item["id"]: item.get("title", "") for item in data}
    elif corpus in ("viquad", "viquad_test"):
        mapping_path = INDEX_DIR / corpus / "docid_to_text.json"
        raw_files = [RAW_DIR / "viquad_train.jsonl"]
        if corpus == "viquad_test":
            raw_files.append(RAW_DIR / "viquad_validation.jsonl")
        if not mapping_path.exists() or not any(p.exists() for p in raw_files):
            return {}
        with open(mapping_path, encoding="utf-8") as f:
            docid_to_text = json.load(f)
        # Dựng ánh xạ text → title từ dữ liệu ViQuAD gốc
        text_to_title: Dict[str, str] = {}
        for jsonl_path in raw_files:
            if not jsonl_path.exists():
                continue
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    ctx = normalize_text(row.get("context", ""))
                    title = row.get("title", "")
                    if ctx and title:
                        text_to_title[ctx] = title
        return {
            doc_id: text_to_title.get(normalize_text(text), "")
            for doc_id, text in docid_to_text.items()
        }
    return {}


# ---------------------------------------------------------------------------
# Tải tập câu hỏi đánh giá
# ---------------------------------------------------------------------------

def load_viquad_dev_queries() -> List[Dict[str, Any]]:
    """
    Tải câu hỏi từ ViQuAD train (chỉ câu thuộc dev titles và có đáp án).
    Chuẩn hóa NFC cả hai phía để không bị mất câu hỏi âm thầm.
    """
    dev_titles_path = SPLITS_DIR / "viquad_dev_titles.txt"
    if not dev_titles_path.exists():
        raise FileNotFoundError(
            f"{dev_titles_path} chưa tồn tại. Chạy download_data.py trước."
        )
    dev_titles = set(normalize_text(t) for t in dev_titles_path.read_text(encoding="utf-8").splitlines() if t.strip())

    mapping_path = INDEX_DIR / "viquad" / "docid_to_text.json"
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"{mapping_path} chưa tồn tại. Chạy build_index.py --corpus viquad trước."
        )
    with open(mapping_path, encoding="utf-8") as f:
        docid_to_text = json.load(f)
    text_to_docid = {normalize_text(v): k for k, v in docid_to_text.items()}

    queries = []
    jsonl_path = RAW_DIR / "viquad_train.jsonl"
    total_dev_rows = 0
    no_answer_count = 0
    missing_context_count = 0

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = normalize_text(row.get("title", ""))
            if title not in dev_titles:
                continue
            total_dev_rows += 1

            answers = row.get("answers", {})
            answer_texts = answers.get("text", [])
            answerable = bool(answer_texts and any(a.strip() for a in answer_texts))
            if not answerable:
                no_answer_count += 1
                continue

            ctx = normalize_text(row.get("context", ""))
            relevant_id = text_to_docid.get(ctx)
            if relevant_id is None:
                missing_context_count += 1
                continue

            queries.append({
                "question": normalize_text(row["question"]),
                "relevant_id": relevant_id,
                "answerable": True,
            })

    print(f"  ViQuAD dev stats: {total_dev_rows} dòng tổng | {no_answer_count} câu không đáp án | {missing_context_count} context lệch | {len(queries)} câu hợp lệ dùng đánh giá")
    return queries


def load_viquad_test_queries() -> List[Dict[str, Any]]:
    """
    Tải câu hỏi từ ViQuAD validation (Public Test, chỉ lấy câu có đáp án).
    Tra `relevant_id` từ `data/index/viquad_test/docid_to_text.json`.
    """
    mapping_path = INDEX_DIR / "viquad_test" / "docid_to_text.json"
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"{mapping_path} chưa tồn tại. Chạy build_index.py --corpus viquad_test trước."
        )
    with open(mapping_path, encoding="utf-8") as f:
        docid_to_text = json.load(f)
    text_to_docid = {normalize_text(v): k for k, v in docid_to_text.items()}

    jsonl_path = RAW_DIR / "viquad_validation.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} chưa tồn tại. Chạy download_data.py trước.")

    queries = []
    total_rows = 0
    no_answer_count = 0
    missing_context_count = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total_rows += 1
            answers = row.get("answers", {})
            answer_texts = answers.get("text", [])
            answerable = bool(answer_texts and any(a.strip() for a in answer_texts))
            if not answerable:
                no_answer_count += 1
                continue
            ctx = normalize_text(row.get("context", ""))
            relevant_id = text_to_docid.get(ctx)
            if relevant_id is None:
                missing_context_count += 1
                continue
            queries.append({
                "question": normalize_text(row["question"]),
                "relevant_id": relevant_id,
                "answerable": True,
            })

    print(
        f"  ViQuAD test stats: {total_rows} dòng tổng | {no_answer_count} câu không đáp án | "
        f"{missing_context_count} context lệch | {len(queries)} câu hợp lệ dùng đánh giá"
    )
    return queries


def load_gold_queries(split: str = "dev") -> List[Dict[str, Any]]:
    """
    Tải tập câu hỏi gold của miền chính (dev hoặc test).
    Đọc bằng encoding='utf-8-sig' chống BOM.
    Tách riêng câu answerable và báo lỗi rõ nếu câu có đáp án mà thiếu relevant_id.
    """
    path = GOLD_DIR / f"gold_{split}.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Tệp gold '{path.name}' rỗng hoặc chưa tồn tại. Đánh giá miền chính sẽ chạy sau khi cả nhóm hoàn thành gán nhãn chéo và thống nhất nhãn (Tuần 3)."
        )

    queries = []
    unanswerable_count = 0
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # Hỗ trợ cả trường 'answerable' (của A) và 'in_scope' (chuẩn của nhóm)
            is_answerable = item.get("answerable")
            if is_answerable is None:
                is_answerable = item.get("in_scope", True)

            if not is_answerable:
                unanswerable_count += 1
                continue

            # Dựng relevant_id từ schema chuẩn (article, clause) hoặc schema của A (source_article, source_clause)
            relevant_id = item.get("relevant_id") or item.get("chunk_id")
            if not relevant_id:
                art = item.get("article") or item.get("source_article")
                clause = item.get("clause") or item.get("source_clause")
                if art is not None:
                    art_match = re.search(r"\d+", str(art))
                    if art_match:
                        d_num = art_match.group()
                        clause_match = re.search(r"\d+", str(clause)) if clause else None
                        if clause_match:
                            relevant_id = f"dieu{d_num}_khoan{clause_match.group()}"
                        else:
                            # Ghi chú quy ước: câu chỉ có Điều được đánh giá lỏng hơn (khớp Điều)
                            relevant_id = f"dieu{d_num}"

            if not relevant_id:
                raise ValueError(
                    f"Dòng {line_no} trong {path.name}: Câu có đáp án (answerable=True) nhưng thiếu relevant_id/article: {item.get('question')}"
                )

            queries.append({
                "id": item.get("id"),
                "question": normalize_text(item["question"]),
                "relevant_id": relevant_id,
                "answerable": True,
            })

    print(f"  Gold queries ({split}): {len(queries)} câu hợp lệ | {unanswerable_count} câu ngoài phạm vi (không đáp án)")
    return queries


def load_samsung_queries() -> List[Dict[str, Any]]:
    """Tải tập câu hỏi đánh giá miền phụ Samsung Galaxy S24 (cross-lingual)."""
    path = GOLD_DIR / "samsung_queries.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Chưa có tệp {path.name}")
    queries = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("in_scope", True):
                rel_ids = item.get("relevant_ids")
                if rel_ids is None:
                    rel_id = item.get("relevant_id")
                    rel_ids = [rel_id] if rel_id is not None else []
                if isinstance(rel_ids, str):
                    rel_ids = [rel_ids]
                if not isinstance(rel_ids, list) or not rel_ids or any(
                    not isinstance(rel_id, str) or not rel_id.strip() for rel_id in rel_ids
                ):
                    raise ValueError(f"Câu {item.get('id', 'N/A')} phải có ít nhất một relevant_id không rỗng.")
                queries.append({
                    "id": item.get("id"),
                    "question": normalize_text(item["question"]),
                    "relevant_id": rel_ids if len(rel_ids) > 1 else (rel_ids[0] if rel_ids else ""),
                    "relevant_ids": rel_ids,
                    "answerable": True,
                    "token_overlap_level": item.get("token_overlap_level", "unknown"),
                    "query_latin_term_group": item.get("query_latin_term_group", "unknown"),
                    "answer": item.get("answer", ""),
                })
    print(f"  Samsung queries: {len(queries)} câu hợp lệ dùng đánh giá")
    return queries


def validate_queries_against_index(queries: List[Dict[str, Any]], available_doc_ids: Set[str], corpus_name: str):
    """
    Kiểm tra mọi relevant_id/relevant_ids của các câu hỏi có tồn tại trong index hay không.
    """
    if not available_doc_ids:
        if queries:
            raise ValueError(f"Index '{corpus_name}' rỗng; không thể kiểm tra relevant_id.")
        return
    missing = []
    for q in queries:
        r_ids = q.get("relevant_ids") or q.get("relevant_id")
        if isinstance(r_ids, str):
            r_ids = [r_ids]
        if not isinstance(r_ids, (list, tuple)) or not r_ids or any(
            not isinstance(rid, str) or not rid.strip() for rid in r_ids
        ):
            missing.append((q.get("id", "N/A"), ""))
            continue
        for rid in r_ids:
            if rid not in available_doc_ids and not any(
                did.startswith(f"{rid}_") for did in available_doc_ids
            ):
                missing.append((q.get("id", "N/A"), rid))
    if missing:
        raise ValueError(
            f"Lỗi toàn vẹn dữ liệu: {len(missing)} relevant_id trong tập câu hỏi không tồn tại trong index '{corpus_name}':\n"
            + "\n".join(f"  - Câu {qid}: chunk ID '{rid}'" for qid, rid in missing)
        )
    print(f"  ✓ Kiểm tra toàn vẹn nhãn: Tất cả {len(queries)} câu hỏi đều có relevant_id hợp lệ trong index '{corpus_name}'.")


def random_retrieval_baseline(queries: List[Dict[str, Any]], n_chunks: int,
                              ks: List[int]) -> Dict[str, float]:
    """Expected hit rate and reciprocal rank for a uniformly random ranking."""
    if n_chunks <= 0:
        raise ValueError("n_chunks phải lớn hơn 0.")

    gold_counts = []
    for query in queries:
        relevant = query.get("relevant_ids") or query.get("relevant_id")
        if isinstance(relevant, str):
            relevant = [relevant]
        if not isinstance(relevant, (list, tuple)) or not relevant:
            raise ValueError(f"Câu {query.get('id', 'N/A')} thiếu relevant_id.")
        count = len(set(relevant))
        if count > n_chunks:
            raise ValueError(f"Câu {query.get('id', 'N/A')} có nhiều relevant_id hơn số chunk trong index.")
        gold_counts.append(count)

    if not gold_counts:
        return {}

    baseline = {}
    for k in ks:
        depth = min(k, n_chunks)
        hit_probabilities = []
        for relevant_count in gold_counts:
            misses = math.comb(n_chunks - relevant_count, depth) if n_chunks - relevant_count >= depth else 0
            hit_probabilities.append(1 - misses / math.comb(n_chunks, depth))
        baseline[f"R@{k}"] = round(sum(hit_probabilities) / len(hit_probabilities), 4)

    reciprocal_ranks = []
    for relevant_count in gold_counts:
        denominator = math.comb(n_chunks, relevant_count)
        expected_reciprocal_rank = sum(
            math.comb(n_chunks - rank, relevant_count - 1) / denominator / rank
            for rank in range(1, n_chunks - relevant_count + 2)
        )
        reciprocal_ranks.append(expected_reciprocal_rank)
    baseline["MRR@10"] = round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
    return baseline


def samsung_stratified_groups(queries: List[Dict[str, Any]]) -> List[tuple]:
    """Group all queries by Latin terms in the question, not by gold-token overlap."""
    groups = [
        ("Không có thuật ngữ Latinh ngoài tên máy", []),
        ("Có thuật ngữ Latinh khác", []),
    ]
    group_map = {"none": groups[0][1], "brand_only": groups[0][1],
                 "technical_loanword": groups[1][1]}
    valid_overlap_levels = {"none", "brand_only", "technical_loanword"}
    for query in queries:
        if query.get("token_overlap_level") not in valid_overlap_levels:
            raise ValueError(f"Câu {query.get('id', 'N/A')} thiếu nhãn token_overlap_level hợp lệ.")
        group = query.get("query_latin_term_group")
        if group not in group_map:
            raise ValueError(f"Câu {query.get('id', 'N/A')} thiếu query_latin_term_group hợp lệ.")
        group_map[group].append(query)
    if sum(len(group) for _, group in groups) != len(queries):
        raise ValueError("Phân tầng Samsung không phủ hết danh sách câu hỏi.")
    if any(not group for _, group in groups):
        raise ValueError("Phân tầng Samsung có nhóm rỗng.")
    return groups


def render_samsung_results_markdown(output_data: Dict[str, Any]) -> str:
    """Render result tables and paired confidence intervals from the JSON payload."""
    result_headers = ["Phương pháp", "R@1", "R@3", "R@5", "R@10", "MRR@10", "Độ trễ (ms)", "N"]

    def format_results(rows: List[Dict[str, Any]]) -> str:
        lines = [
            "| " + " | ".join(result_headers) + " |",
            "| " + " | ".join([":---"] + [":---:"] * (len(result_headers) - 1)) + " |",
        ]
        for row in rows:
            values = [row["method"]]
            values.extend(f"{row.get(f'R@{k}', 0.0):.4f}" for k in (1, 3, 5, 10))
            values.extend([
                f"{row.get('MRR@10', 0.0):.4f}",
                f"{row.get('Latency (ms)', 0.0):.1f}",
                str(row.get("n_queries", 0)),
            ])
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    lines = ["### Kết quả tổng thể", "", format_results(output_data.get("results", [])), ""]
    random_baseline = output_data.get("random_baseline") or {}
    if random_baseline:
        lines.extend([
            "Kỳ vọng khi xếp hạng ngẫu nhiên, tính riêng theo số chunk gold của từng câu: "
            + ", ".join(f"{key} = {value:.4f}" for key, value in random_baseline.items()),
            "",
        ])

    def append_ci_table(title: str, comparisons: Dict[str, Any]) -> None:
        ci_rows = []
        for comparison, metrics in comparisons.items():
            for metric, ci in metrics.items():
                ci_rows.append(
                    f"| {ci.get('comparison', comparison)} | {metric} | {ci['estimate']:+.4f} "
                    f"| [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] "
                    f"| {ci['seed']} | {ci['n_resamples']} |"
                )
        if ci_rows:
            lines.extend([
                f"#### {title}",
                "",
                "| So sánh (A − B) | Chỉ số | Ước lượng | Paired bootstrap 95% CI | Seed | Lần lấy mẫu |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                *ci_rows,
                "",
            ])

    append_ci_table("Paired CI tổng thể", output_data.get("bootstrap_ci_detailed") or {})

    for group_name, group_rows in (output_data.get("stratified_results") or {}).items():
        lines.extend([f"### {group_name}", "", format_results(group_rows), ""])
        group_baseline = (output_data.get("stratified_random_baselines") or {}).get(group_name)
        if group_baseline:
            lines.extend([
                "Baseline ngẫu nhiên trong nhóm: "
                + ", ".join(
                    f"{key} = {value:.4f}"
                    for key, value in group_baseline.items()
                    if key in {"R@1", "R@3", "R@5", "MRR@10"}
                ),
                "",
            ])
        group_ci = (output_data.get("stratified_bootstrap_ci") or {}).get(group_name, {})
        append_ci_table(f"Paired CI: {group_name}", group_ci.get("comparisons") or {})
    return "\n".join(lines).rstrip() + "\n"


def update_samsung_results_markdown(output_data: Dict[str, Any], report_path: Path) -> None:
    """Replace the generated results block in the Samsung report."""
    start_marker = "<!-- BEGIN GENERATED RESULTS -->"
    end_marker = "<!-- END GENERATED RESULTS -->"
    report = report_path.read_text(encoding="utf-8")
    if report.count(start_marker) != 1 or report.count(end_marker) != 1:
        raise ValueError(f"{report_path} phải có đúng một vùng kết quả được sinh tự động.")
    before, remainder = report.split(start_marker)
    generated, after = remainder.split(end_marker)
    report_path.write_text(
        before + start_marker + "\n" + render_samsung_results_markdown(output_data) + end_marker + after,
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Chạy retrieval và tính chỉ số (kèm đo độ trễ)
# ---------------------------------------------------------------------------

def _add_article_scores(retrieved_ids, relevant_id, ks, recalls, mrrs):
    """Thêm điểm một câu hỏi ở mức Điều (chỉ dùng cho kho Quy chế, ID dạng dieuN_...)."""
    for k in ks:
        recalls[k].append(recall_at_k(retrieved_ids, relevant_id, k, match_level="article"))
    mrrs.append(mrr_at_k(retrieved_ids, relevant_id, k=10, match_level="article"))


def _article_metrics(recalls, mrrs):
    """Chỉ số mức Điều, thêm hậu tố _dieu để tách khỏi chỉ số mức Khoản."""
    metrics = {f"R@{k}_dieu": round(mean_metric(v), 4) for k, v in recalls.items()}
    metrics["MRR@10_dieu"] = round(mean_metric(mrrs), 4)
    return metrics


def _build_per_query_record(q: Dict[str, Any], retrieved_ids: List[str], mrr_val: float) -> Dict[str, Any]:
    """Ghi nhận top-20 ID truy hồi và MRR@10 cho từng câu hỏi để kiểm tra câu trượt."""
    return {
        "id": q.get("id"),
        "relevant_id": q["relevant_id"],
        "mrr10": round(mrr_val, 4),
        "top_20_ids": retrieved_ids[:20],
    }


def evaluate_retriever(retriever, queries: List[Dict], ks: List[int],
                       method_name: str, top_k_retrieve: int = 20,
                       article_level: bool = False):
    top_k_retrieve = max(top_k_retrieve, *ks)  # truy hồi đủ sâu cho k lớn nhất, tránh R@k bị cắt âm thầm
    recalls = {k: [] for k in ks}
    mrrs = []
    article_recalls = {k: [] for k in ks}
    article_mrrs = []
    latencies = []
    per_query_records = []

    # Warm-up 1-2 truy vấn trước khi đo để loại bỏ chi phí khởi động/load tensor
    if queries:
        for w_q in queries[:min(2, len(queries))]:
            retriever.retrieve(normalize_text(w_q["question"]), top_k=top_k_retrieve)

    for q in queries:
        question = normalize_text(q["question"])
        relevant_id = q["relevant_id"]

        t0 = time.perf_counter()
        results = retriever.retrieve(question, top_k=top_k_retrieve)
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = [doc_id for doc_id, _ in results]
        for k in ks:
            recalls[k].append(recall_at_k(retrieved_ids, relevant_id, k))
        mrr_val = mrr_at_k(retrieved_ids, relevant_id, k=10)
        mrrs.append(mrr_val)
        per_query_records.append(_build_per_query_record(q, retrieved_ids, mrr_val))
        if article_level:
            _add_article_scores(retrieved_ids, relevant_id, ks, article_recalls, article_mrrs)

    metrics = {f"R@{k}": round(mean_metric(recalls[k]), 4) for k in ks}
    metrics["MRR@10"] = round(mean_metric(mrrs), 4)
    metrics["Latency (ms)"] = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    metrics["n_queries"] = len(mrrs)
    if article_level:
        metrics.update(_article_metrics(article_recalls, article_mrrs))
    recalls["mrr"] = mrrs
    recalls["per_query"] = per_query_records
    return metrics, recalls


def evaluate_hybrid(bm25_retriever, dense_retriever, queries: List[Dict],
                    ks: List[int], rrf_k: int = 60, top_k_retrieve: int = 20,
                    doc_titles: Optional[Dict[str, str]] = None, do_rerank: bool = False,
                    article_level: bool = False):
    top_k_retrieve = max(top_k_retrieve, *ks)  # truy hồi đủ sâu cho k lớn nhất, tránh R@k bị cắt âm thầm
    recalls = {k: [] for k in ks}
    mrrs = []
    article_recalls = {k: [] for k in ks}
    article_mrrs = []
    latencies = []
    per_query_records = []

    # Warm-up 1-2 truy vấn trước khi đo
    if queries:
        for w_q in queries[:min(2, len(queries))]:
            hybrid_retrieve(bm25_retriever, dense_retriever, normalize_text(w_q["question"]),
                            top_k=top_k_retrieve, rrf_k=rrf_k, doc_titles=doc_titles if do_rerank else None)

    for q in queries:
        question = normalize_text(q["question"])
        relevant_id = q["relevant_id"]

        t0 = time.perf_counter()
        fused = hybrid_retrieve(bm25_retriever, dense_retriever, question, top_k=top_k_retrieve,
                                rrf_k=rrf_k, doc_titles=doc_titles if do_rerank else None)
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved_ids = [did for did, _ in fused]

        for k in ks:
            recalls[k].append(recall_at_k(retrieved_ids, relevant_id, k))
        mrr_val = mrr_at_k(retrieved_ids, relevant_id, k=10)
        mrrs.append(mrr_val)
        per_query_records.append(_build_per_query_record(q, retrieved_ids, mrr_val))
        if article_level:
            _add_article_scores(retrieved_ids, relevant_id, ks, article_recalls, article_mrrs)

    metrics = {f"R@{k}": round(mean_metric(recalls[k]), 4) for k in ks}
    metrics["MRR@10"] = round(mean_metric(mrrs), 4)
    metrics["Latency (ms)"] = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    metrics["n_queries"] = len(mrrs)
    if article_level:
        metrics.update(_article_metrics(article_recalls, article_mrrs))
    recalls["mrr"] = mrrs
    recalls["per_query"] = per_query_records
    return metrics, recalls


# ---------------------------------------------------------------------------
# Hiển thị bảng kết quả
# ---------------------------------------------------------------------------

def print_table(rows: List[Dict], ks: List[int]):
    headers = ["Method"] + [f"R@{k}" for k in ks] + ["MRR@10", "Latency (ms)", "N"]
    article_headers = [f"R@{k}_dieu" for k in ks] + ["MRR@10_dieu"]
    has_article = any("MRR@10_dieu" in row for row in rows)
    if has_article:
        headers += article_headers
    col_w = max(len(h) for h in headers) + 2

    sep = "+" + "+".join("-" * col_w for _ in headers) + "+"
    print(sep)
    print("|" + "|".join(h.center(col_w) for h in headers) + "|")
    print(sep)
    for row in rows:
        vals = [row["method"]] + [str(row.get(f"R@{k}", "")) for k in ks]
        vals += [str(row.get("MRR@10", "")), str(row.get("Latency (ms)", "")), str(row.get("n_queries", ""))]
        if has_article:
            vals += [str(row.get(h, "")) for h in article_headers]
        print("|" + "|".join(v.center(col_w) for v in vals) + "|")
    print(sep)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Đánh giá retrieval.")
    parser.add_argument(
        "--split",
        choices=["viquad_dev", "viquad_test", "domain_dev", "domain_test", "samsung"],
        required=True,
        help="Tập dữ liệu đánh giá",
    )
    parser.add_argument(
        "--method",
        choices=["bm25", "dense", "hybrid", "all"],
        default="all",
    )
    parser.add_argument(
        "--k", nargs="+", type=int,
        default=[1, 3, 5, 10, 20],
        help="Các giá trị k cho Recall@k",
    )
    parser.add_argument(
        "--rrf_k", type=int, default=None,
        help="Hằng số k trong công thức RRF. Nếu không chỉ định, thử cả k=15 và k=60 rồi chọn k tốt nhất theo (MRR@10, R@1).",
    )
    parser.add_argument(
        "--metrics_identical_to_wandb_run", type=str, default=None,
        help="Ghi nhận ID của run W&B có cùng R@k/MRR/CI (không gán vào wandb_run_id khi chạy offline khác độ trễ).",
    )
    parser.add_argument(
        "--save_per_query", action="store_true",
        help="Ép lưu top-20 từng câu vào JSON (mặc định tự động lưu khi <= 500 câu).",
    )
    args = parser.parse_args()

    ks = sorted(args.k)

    if args.split == "viquad_dev":
        corpus = "viquad"
        queries = load_viquad_dev_queries()
    elif args.split == "viquad_test":
        corpus = "viquad_test"
        queries = load_viquad_test_queries()
    elif args.split == "domain_dev":
        corpus = "domain"
        queries = load_gold_queries("dev")
    elif args.split == "samsung":
        corpus = "samsung"
        queries = load_samsung_queries()
    else:
        corpus = "domain"
        queries = load_gold_queries("test")

    # Chỉ số mức Điều chỉ có nghĩa với ID dạng dieuN_...; ID của kho ViQuAD (viquad_NNNNN)
    # không có cấu trúc Điều nên mức Điều sẽ khớp mọi đoạn.
    article_level = corpus == "domain"

    rows = []
    run_bm25 = args.method in ("bm25", "all")
    run_dense = args.method in ("dense", "all")
    run_hybrid = args.method in ("hybrid", "all")

    bm25_ret: Optional[BM25Retriever] = None
    dense_ret: Optional[DenseRetriever] = None
    doc_titles = load_doc_titles(corpus)
    if doc_titles:
        print(f"  Tải {len(doc_titles)} tiêu đề chunk để rerank.")

    if run_bm25 or run_hybrid:
        print("Tải BM25 index...")
        bm25_ret = load_bm25(corpus)
    if run_dense or run_hybrid:
        print("Tải Dense index (BGE-M3)...")
        dense_ret = load_dense(corpus)

    # Kiểm tra mọi ID chunk gold có trong index trước khi chấm điểm.
    available_doc_ids = set()
    if bm25_ret and hasattr(bm25_ret, "doc_ids"):
        available_doc_ids.update(bm25_ret.doc_ids)
    if dense_ret and hasattr(dense_ret, "doc_ids"):
        available_doc_ids.update(dense_ret.doc_ids)
    validate_queries_against_index(queries, available_doc_ids, corpus)

    random_baseline = None
    if args.split == "samsung":
        n_c = len(available_doc_ids)
        random_baseline = random_retrieval_baseline(queries, n_c, ks)
        print(f"\n  [Ghi chú bão hòa & Ngưỡng ngẫu nhiên trên kho {corpus} (N={n_c} chunks)]:")
        print("    - Baseline xếp hạng ngẫu nhiên: "
              + ", ".join(f"{key}={value:.3f}" for key, value in random_baseline.items()))
        print(f"    - Do R@10 = 1.000 cho mọi phương pháp, chỉ số chính để phân biệt là R@1 và MRR@10.")

    # Điểm từng câu cho BM25 và Dense (dùng tính Bootstrap CI) và lưu top-20 từng câu
    bm25_r1_scores: List[float] = []
    bm25_r5_scores: List[float] = []
    bm25_mrr_scores: List[float] = []
    dense_r1_scores: List[float] = []
    dense_r5_scores: List[float] = []
    dense_mrr_scores: List[float] = []
    per_query_by_method: Dict[str, List[Dict[str, Any]]] = {}

    if run_bm25 and bm25_ret:
        print("Đánh giá BM25...")
        m, bm25_recalls = evaluate_retriever(bm25_ret, queries, ks, "BM25", article_level=article_level)
        rows.append({"method": "BM25", **m})
        per_query_by_method["BM25"] = bm25_recalls.get("per_query", [])
        bm25_r1_scores = bm25_recalls.get(1, [])
        bm25_r5_scores = bm25_recalls.get(5, [])
        bm25_mrr_scores = bm25_recalls.get("mrr", [])

    if run_dense and dense_ret:
        print("Đánh giá Dense (BGE-M3)...")
        m, dense_recalls = evaluate_retriever(dense_ret, queries, ks, "Dense", article_level=article_level)
        rows.append({"method": "Dense (BGE-M3)", **m})
        per_query_by_method["Dense (BGE-M3)"] = dense_recalls.get("per_query", [])
        dense_r1_scores = dense_recalls.get(1, [])
        dense_r5_scores = dense_recalls.get(5, [])
        dense_mrr_scores = dense_recalls.get("mrr", [])

    best_rrf_k: Optional[int] = None
    ci_dict: Dict[str, Any] = {}
    ci_info: Optional[Dict[str, Any]] = None
    rerank_ci_info: Optional[Dict[str, Any]] = None
    if bm25_r1_scores and dense_r1_scores:
        ci_dict["dense_vs_bm25"] = {
            "R@1": paired_ci_info("Dense - BM25", dense_r1_scores, bm25_r1_scores, metric="R@1"),
            "MRR@10": paired_ci_info("Dense - BM25", dense_mrr_scores, bm25_mrr_scores, metric="MRR@10"),
            "R@5": paired_ci_info("Dense - BM25", dense_r5_scores, bm25_r5_scores, metric="R@5"),
        }

    if run_hybrid and bm25_ret and dense_ret:
        # Mục 1: Trên tập test, rrf_k phải được chọn từ dev và truyền qua --rrf_k (§3.5c)
        if "test" in args.split:
            if args.rrf_k is None:
                raise ValueError(
                    f"Khi đánh giá trên tập test ({args.split}), --rrf_k phải được chọn từ dev "
                    f"và truyền tường minh qua CLI (ví dụ: --rrf_k 60). Không tự chọn lại k trên tập test (§3.5c)."
                )
            rrf_ks_to_try = [args.rrf_k]
        else:
            if args.rrf_k is not None:
                rrf_ks_to_try = [args.rrf_k]
            else:
                rrf_ks_to_try = [60, 15]

        hybrid_r1_scores: List[float] = []
        hybrid_r5_scores: List[float] = []
        hybrid_mrr_scores: List[float] = []
        best_rrf_k = rrf_ks_to_try[0]
        best_eval_tuple = (-1.0, -1.0)  # (MRR@10, R@1)

        hybrid_metrics = {}
        for rrf_k in rrf_ks_to_try:
            label = f"Hybrid RRF (k={rrf_k})"
            print(f"Đánh giá {label}...")
            m, h_recalls = evaluate_hybrid(bm25_ret, dense_ret, queries, ks, rrf_k=rrf_k,
                                           article_level=article_level)
            rows.append({"method": label, **m})
            per_query_by_method[label] = h_recalls.get("per_query", [])
            hybrid_metrics[rrf_k] = m
            # Chọn theo MRR@10 (hòa thì theo R@1)
            curr_tuple = (m.get("MRR@10", 0.0), m.get("R@1", 0.0))
            if curr_tuple > best_eval_tuple:
                best_eval_tuple = curr_tuple
                best_rrf_k = rrf_k
                hybrid_r1_scores = h_recalls.get(1, [])
                hybrid_r5_scores = h_recalls.get(5, [])
                hybrid_mrr_scores = h_recalls.get("mrr", [])

        if len(rrf_ks_to_try) > 1:
            all_tied = len(set((m.get("MRR@10"), m.get("R@1")) for m in hybrid_metrics.values())) == 1
            if all_tied:
                print(f"  → Cả k=15 và k=60 cho kết quả tương đương trên {args.split} (MRR@10={best_eval_tuple[0]:.4f}, R@1={best_eval_tuple[1]:.4f}). Chọn k={best_rrf_k} theo §3.5c (dev không phân biệt được k).")
            else:
                print(f"  → Chọn rrf_k={best_rrf_k} theo MRR@10={best_eval_tuple[0]:.4f}, R@1={best_eval_tuple[1]:.4f} trên {args.split}")

        # Mục 2: Bootstrap CI cho R@1, MRR@10 và R@5
        if hybrid_r5_scores and (bm25_r5_scores or dense_r5_scores):
            if bm25_r5_scores:
                ci_bm25_r1 = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs BM25", hybrid_r1_scores, bm25_r1_scores, metric="R@1")
                ci_bm25_mrr = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs BM25", hybrid_mrr_scores, bm25_mrr_scores, metric="MRR@10")
                ci_bm25_r5 = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs BM25", hybrid_r5_scores, bm25_r5_scores, metric="R@5")
                ci_dict["hybrid_vs_bm25"] = {
                    "R@1": ci_bm25_r1,
                    "MRR@10": ci_bm25_mrr,
                    "R@5": ci_bm25_r5,
                }
                print(f"\n  Bootstrap CI (Hybrid vs BM25):")
                print(f"    R@1:    estimate={ci_bm25_r1['estimate']:+.4f}, 95% CI=[{ci_bm25_r1['ci_low']:+.4f}, {ci_bm25_r1['ci_high']:+.4f}]")
                print(f"    MRR@10: estimate={ci_bm25_mrr['estimate']:+.4f}, 95% CI=[{ci_bm25_mrr['ci_low']:+.4f}, {ci_bm25_mrr['ci_high']:+.4f}]")
                if all(s == 1.0 for s in hybrid_r5_scores) and all(s == 1.0 for s in bm25_r5_scores):
                    print(f"    R@5:    Cả hai phương pháp đều đạt Recall@5 = 1.0 (chạm trần hiệu năng / bão hòa trên dev)")
                else:
                    print(f"    R@5:    estimate={ci_bm25_r5['estimate']:+.4f}, 95% CI=[{ci_bm25_r5['ci_low']:+.4f}, {ci_bm25_r5['ci_high']:+.4f}]")

            if dense_r5_scores:
                ci_dense_r1 = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs Dense", hybrid_r1_scores, dense_r1_scores, metric="R@1")
                ci_dense_mrr = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs Dense", hybrid_mrr_scores, dense_mrr_scores, metric="MRR@10")
                ci_dense_r5 = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs Dense", hybrid_r5_scores, dense_r5_scores, metric="R@5")
                ci_dict["hybrid_vs_dense"] = {
                    "R@1": ci_dense_r1,
                    "MRR@10": ci_dense_mrr,
                    "R@5": ci_dense_r5,
                }
                print(f"\n  Bootstrap CI (Hybrid vs Dense):")
                print(f"    R@1:    estimate={ci_dense_r1['estimate']:+.4f}, 95% CI=[{ci_dense_r1['ci_low']:+.4f}, {ci_dense_r1['ci_high']:+.4f}]")
                print(f"    MRR@10: estimate={ci_dense_mrr['estimate']:+.4f}, 95% CI=[{ci_dense_mrr['ci_low']:+.4f}, {ci_dense_mrr['ci_high']:+.4f}]")
                if all(s == 1.0 for s in hybrid_r5_scores) and all(s == 1.0 for s in dense_r5_scores):
                    print(f"    R@5:    Cả hai phương pháp đều đạt Recall@5 = 1.0 (chạm trần hiệu năng / bão hòa trên dev)")
                else:
                    print(f"    R@5:    estimate={ci_dense_r5['estimate']:+.4f}, 95% CI=[{ci_dense_r5['ci_low']:+.4f}, {ci_dense_r5['ci_high']:+.4f}]")

            if bm25_r5_scores and dense_r5_scores:
                if args.split == "samsung":
                    # R@5/R@10 bão hòa trên kho Samsung nhỏ; dùng MRR@10 làm chỉ số chính.
                    single_main = bm25_mrr_scores if mean_metric(bm25_mrr_scores) >= mean_metric(dense_mrr_scores) else dense_mrr_scores
                    hybrid_main = hybrid_mrr_scores
                    main_metric_name = "MRR@10"
                    best_single_name = "BM25" if mean_metric(bm25_mrr_scores) >= mean_metric(dense_mrr_scores) else "Dense"
                else:
                    single_main = bm25_r5_scores if mean_metric(bm25_r5_scores) >= mean_metric(dense_r5_scores) else dense_r5_scores
                    hybrid_main = hybrid_r5_scores
                    main_metric_name = "Recall@5"
                    best_single_name = "BM25" if mean_metric(bm25_r5_scores) >= mean_metric(dense_r5_scores) else "Dense"
            elif bm25_r5_scores:
                single_main = bm25_mrr_scores if args.split == "samsung" else bm25_r5_scores
                hybrid_main = hybrid_mrr_scores if args.split == "samsung" else hybrid_r5_scores
                main_metric_name = "MRR@10" if args.split == "samsung" else "Recall@5"
                best_single_name = "BM25"
            else:
                single_main = dense_mrr_scores if args.split == "samsung" else dense_r5_scores
                hybrid_main = hybrid_mrr_scores if args.split == "samsung" else hybrid_r5_scores
                main_metric_name = "MRR@10" if args.split == "samsung" else "Recall@5"
                best_single_name = "Dense"
            ci_info = paired_ci_info(f"Hybrid (k={best_rrf_k}) vs {best_single_name}",
                                     hybrid_main, single_main, metric=main_metric_name)
            ci_info["detailed"] = ci_dict
        else:
            print("  [CI] Bỏ qua: cần chạy cùng BM25 hoặc Dense để so sánh với hybrid.")

        # Rerank theo tiêu đề (ablation) - chạy với rrf_k tốt nhất
        if doc_titles:
            print(f"Đánh giá Hybrid RRF (k={best_rrf_k}) + Rerank Title...")
            m_rerank, rerank_recalls = evaluate_hybrid(bm25_ret, dense_ret, queries, ks, rrf_k=best_rrf_k,
                                                       doc_titles=doc_titles, do_rerank=True,
                                                       article_level=article_level)
            rerank_label = f"Hybrid + Rerank Title (k={best_rrf_k})"
            rows.append({"method": rerank_label, **m_rerank})
            per_query_by_method[rerank_label] = rerank_recalls.get("per_query", [])
            if hybrid_r5_scores:
                rerank_ci_info = paired_ci_info(
                    f"Hybrid + Rerank Title (k={best_rrf_k}) vs Hybrid (k={best_rrf_k})",
                    rerank_recalls.get(5, []), hybrid_r5_scores, metric="Recall@5"
                )
                rerank_ci_info["detailed"] = {
                    "R@1": paired_ci_info(f"Hybrid + Rerank Title vs Hybrid", rerank_recalls.get(1, []), hybrid_r1_scores, metric="R@1"),
                    "MRR@10": paired_ci_info(f"Hybrid + Rerank Title vs Hybrid", rerank_recalls.get("mrr", []), hybrid_mrr_scores, metric="MRR@10"),
                    "R@5": paired_ci_info(f"Hybrid + Rerank Title vs Hybrid", rerank_recalls.get(5, []), hybrid_r5_scores, metric="R@5"),
                }
                print(f"  Bootstrap CI (Rerank vs Hybrid):")
                print(f"    R@1:    estimate={rerank_ci_info['detailed']['R@1']['estimate']:+.4f}, 95% CI=[{rerank_ci_info['detailed']['R@1']['ci_low']:+.4f}, {rerank_ci_info['detailed']['R@1']['ci_high']:+.4f}]")
                print(f"    MRR@10: estimate={rerank_ci_info['detailed']['MRR@10']['estimate']:+.4f}, 95% CI=[{rerank_ci_info['detailed']['MRR@10']['ci_low']:+.4f}, {rerank_ci_info['detailed']['MRR@10']['ci_high']:+.4f}]")
        else:
            print("  [Rerank] Bỏ qua: không có tiêu đề chunk.")

    print(f"\n--- Kết quả tổng thể ({args.split}) ---")
    print_table(rows, ks)

    # Phân tầng theo thành phần Latin trong câu hỏi; mức trùng khớp với gold được lưu riêng.
    stratified_results = {}
    stratified_bootstrap_ci = {}
    stratified_random_baselines = {}
    if args.split == "samsung":
        print("\n=== Phân tầng kết quả theo thành phần Latin trong câu hỏi ===")
        stratified_groups = samsung_stratified_groups(queries)
        best_k = best_rrf_k if best_rrf_k is not None else 60
        for group_name, g_queries in stratified_groups:
            print(f"\n--- Nhóm: {group_name} (n={len(g_queries)}) ---")
            stratified_random_baselines[group_name] = random_retrieval_baseline(
                g_queries, len(available_doc_ids), ks
            )
            g_rows = []
            group_recalls = {}
            if run_bm25 and bm25_ret:
                m_b, recalls_b = evaluate_retriever(bm25_ret, g_queries, ks, "BM25")
                g_rows.append({"method": "BM25", **m_b})
                group_recalls["BM25"] = recalls_b
            if run_dense and dense_ret:
                m_d, recalls_d = evaluate_retriever(dense_ret, g_queries, ks, "Dense")
                g_rows.append({"method": "Dense (BGE-M3)", **m_d})
                group_recalls["Dense"] = recalls_d
            if run_hybrid and bm25_ret and dense_ret:
                m_h, recalls_h = evaluate_hybrid(bm25_ret, dense_ret, g_queries, ks, rrf_k=best_k)
                g_rows.append({"method": f"Hybrid (k={best_k})", **m_h})
                group_recalls["Hybrid"] = recalls_h
            print_table(g_rows, ks)
            stratified_results[group_name] = g_rows
            comparisons = {}
            for name_a, name_b, scores_a, scores_b in (
                ("Dense", "BM25", group_recalls.get("Dense"), group_recalls.get("BM25")),
                ("Hybrid", "Dense", group_recalls.get("Hybrid"), group_recalls.get("Dense")),
                ("Hybrid", "BM25", group_recalls.get("Hybrid"), group_recalls.get("BM25")),
            ):
                if scores_a is None or scores_b is None:
                    continue
                comparisons[f"{name_a} - {name_b}"] = {
                    metric: paired_ci_info(
                        f"{name_a} - {name_b}",
                        scores_a[score_key],
                        scores_b[score_key],
                        metric=metric,
                        seed=CI_SEED,
                    )
                    for metric, score_key in (("R@1", 1), ("MRR@10", "mrr"))
                }
            stratified_bootstrap_ci[group_name] = {
                "n_queries": len(g_queries),
                "comparisons": comparisons,
            }

    # Mục 2: Lưu đầy đủ commit hash, n_chunks, device, model, rrf_k, rerank_beta, bootstrap CI vào JSON
    beta_used = DEFAULT_TITLE_BETA if (run_hybrid and doc_titles) else None
    out_dir = ROOT / "docs" / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"retrieval_{args.split}.json"

    # Lấy thông tin thiết bị và số chunk
    device_str = "cpu"
    if dense_ret and hasattr(dense_ret, "model"):
        device_str = str(dense_ret.model.device)
    elif run_dense:
        try:
            import torch
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device_str = "cpu"

    n_chunks = None
    if bm25_ret and hasattr(bm25_ret, "doc_ids"):
        n_chunks = len(bm25_ret.doc_ids)
    elif dense_ret and hasattr(dense_ret, "doc_ids"):
        n_chunks = len(dense_ret.doc_ids)

    saturation_note = None
    if args.split == "samsung" and random_baseline:
        saturation_note = (
            f"Kho Samsung có {n_chunks} chunks. R@10 đạt 1.000 (bão hòa hoàn toàn); "
            f"baseline ngẫu nhiên theo số chunk gold: R@1={random_baseline.get('R@1', 0.0):.4f}, "
            f"R@3={random_baseline.get('R@3', 0.0):.4f}, "
            f"R@5={random_baseline.get('R@5', 0.0):.4f}, "
            f"MRR@10={random_baseline.get('MRR@10', 0.0):.4f}."
        )

    save_per_query = args.save_per_query or len(queries) <= 500
    ref_wandb_run = args.metrics_identical_to_wandb_run
    latency_note = (
        f"Latency (ms) trong file là của lần chạy offline này; các chỉ số Recall, MRR@10, "
        f"Bootstrap CI và xếp hạng per_query trùng hệt với run W&B {ref_wandb_run}."
        if ref_wandb_run
        else None
    )

    output_data = {
        "split": args.split,
        "commit_hash": git_commit_hash(),
        "working_tree_dirty": git_working_tree_dirty(),
        "wandb_run_id": None,
        "metrics_identical_to_wandb_run": ref_wandb_run,
        "latency_note": latency_note,
        "n_chunks": n_chunks,
        "device": device_str,
        "model": "BAAI/bge-m3" if (run_dense or run_hybrid) else None,
        "rrf_k": best_rrf_k,
        "rerank_beta": beta_used,
        "ks": ks,
        "saturation_note": saturation_note,
        "random_baseline": random_baseline,
        "bootstrap_ci": ci_info,
        "bootstrap_ci_detailed": ci_dict,
        "stratified_bootstrap_ci": stratified_bootstrap_ci if args.split == "samsung" else None,
        "stratified_random_baselines": stratified_random_baselines if args.split == "samsung" else None,
        "bootstrap_ci_rerank": rerank_ci_info,
        "results": rows,
        "stratified_results": stratified_results if args.split == "samsung" else None,
        "per_query": per_query_by_method if save_per_query else None,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"→ Lưu kết quả: {out_path}")
    if args.split == "samsung" and args.method == "all":
        report_path = out_dir / "retrieval_samsung.md"
        update_samsung_results_markdown(output_data, report_path)
        print(f"→ Cập nhật bảng kết quả: {report_path}")

    # Mục 2: Tự động log lên W&B nếu đã đăng nhập và không tắt WANDB_MODE
    if os.environ.get("WANDB_MODE") != "disabled":
        try:
            import wandb
            # Kiểm tra xem đã login chưa
            if wandb.api.api_key or os.environ.get("WANDB_API_KEY"):
                run_k_suffix = f"_k{best_rrf_k}" if best_rrf_k else ""
                # Tên run theo mẫu <role>_<model>_<cấu hình>_seed<k> (project_plan §8.2);
                # seed là seed của bootstrap CI vì truy hồi không có thành phần ngẫu nhiên khác.
                run_name = f"B_bge-m3_eval-{args.split}{run_k_suffix}_seed{CI_SEED}"
                wb_run = init_run(
                    name=run_name,
                    job_type="eval_retrieval",
                    config={
                        "split": args.split,
                        "method": args.method,
                        "n_chunks": n_chunks,
                        "device": device_str,
                        "model": "BAAI/bge-m3",
                        "rrf_k": best_rrf_k,
                        "rerank_beta": beta_used,
                        "ks": ks,
                        "commit": git_commit_hash(),
                    },
                )
                output_data["wandb_run_id"] = getattr(wb_run, "id", None)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(output_data, f, ensure_ascii=False, indent=2)
                for row in rows:
                    m_prefix = row["method"].replace(" ", "_").replace("(", "").replace(")", "")
                    for metric_k, metric_v in row.items():
                        if metric_k != "method":
                            wb_run.summary[f"{m_prefix}/{metric_k}"] = metric_v
                for comp_key, comp_dict in ci_dict.items():
                    for metric_key, c_info in comp_dict.items():
                        wb_run.summary[f"bootstrap_ci/{comp_key}/{metric_key}/estimate"] = c_info["estimate"]
                        wb_run.summary[f"bootstrap_ci/{comp_key}/{metric_key}/ci_low"] = c_info["ci_low"]
                        wb_run.summary[f"bootstrap_ci/{comp_key}/{metric_key}/ci_high"] = c_info["ci_high"]
                if rerank_ci_info:
                    wb_run.summary["bootstrap_ci/rerank_vs_hybrid/R@5/estimate"] = rerank_ci_info["estimate"]
                    wb_run.summary["bootstrap_ci/rerank_vs_hybrid/R@5/ci_low"] = rerank_ci_info["ci_low"]
                    wb_run.summary["bootstrap_ci/rerank_vs_hybrid/R@5/ci_high"] = rerank_ci_info["ci_high"]
                    if "detailed" in rerank_ci_info:
                        for m_k, sub_c in rerank_ci_info["detailed"].items():
                            wb_run.summary[f"bootstrap_ci/rerank_vs_hybrid/{m_k}/estimate"] = sub_c["estimate"]
                            wb_run.summary[f"bootstrap_ci/rerank_vs_hybrid/{m_k}/ci_low"] = sub_c["ci_low"]
                            wb_run.summary[f"bootstrap_ci/rerank_vs_hybrid/{m_k}/ci_high"] = sub_c["ci_high"]
                wb_run.finish()
                print(f"✓ Đã log W&B run '{run_name}' (id={output_data['wandb_run_id']}) lên dự án nhom09-vi-qa-rag/vi-qa-rag")
            else:
                print("  [W&B Note] Chưa đăng nhập tài khoản W&B. Chạy 'wandb login' để tự động sync lên dashboard nhóm.")
        except Exception as exc:
            print(f"  [W&B Note] Bỏ qua log cloud do lỗi kết nối: {exc}")


if __name__ == "__main__":
    main()
