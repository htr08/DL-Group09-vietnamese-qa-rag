"""So sánh chế độ sinh (Qwen) và chế độ trích xuất (PhoBERT) trên 30 câu dev từ kết quả đã lưu.

Chỉ đọc các file kết quả của notebook 07/09 (chế độ sinh) và notebook 08 (chế độ trích xuất), không
chạy mô hình. Phần tự động gồm câu từ chối, F1 token so với đáp án gold (chỉ tham khảo, vì câu trả
lời sinh dài hơn span gold), độ dài câu trả lời và độ trễ. Nhãn đúng/sai/ảo giác do người chấm gán
bằng `scripts/grading_tool.py`.

Cột từ chối dùng `is_refusal` (đúng câu từ chối cố định), nên chỉ so sánh được cho biến thể `constrained`
và chế độ trích xuất; biến thể `unconstrained` không được yêu cầu dùng câu đó nên số từ chối của nó thấp
hơn thực tế. Với biến thể này, tỷ lệ từ chối lấy từ nhãn chấm tay.

Sử dụng (từ thư mục gốc repo):
    python scripts/compare_modes_dev.py \\
        --generation docs/results/prompt_ablation_dev/prompt_ablation_dev_results.json --variant constrained \\
        --extractive docs/results/extractive_dev/extractive_dev_results.json \\
        --json docs/results/modes_dev/modes_dev_comparison.json --csv docs/results/modes_dev/modes_dev_items.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    if _stream.encoding and _stream.encoding.lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8")

from src.generate import is_refusal  # noqa: E402
from src.qa_metrics import exact_match_score, f1_score, normalize_answer  # noqa: E402

_CITATION_RE = re.compile(r"\[\d+\]")


def load_generation_items(results: dict, variant: str | None) -> list[dict]:
    """Lấy danh sách câu của chế độ sinh; file của notebook 09 chia theo biến thể, file của notebook 07 thì không."""
    items = results["items"]
    if isinstance(items, dict):
        if variant not in items:
            raise ValueError(f"cần --variant, một trong {sorted(items)}; nhận {variant!r}")
        return items[variant]
    if variant is not None:
        raise ValueError("file kết quả không chia theo biến thể; bỏ --variant")
    return items


def _by_id(items: list[dict], name: str) -> dict:
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: có id trùng")
    return {i["id"]: i for i in items}


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def compare_modes(gold: list[dict], generation: list[dict], extractive: list[dict]) -> dict:
    """Ghép từng câu của hai chế độ theo `id` và tổng hợp; `gold` là danh sách dòng của gold_dev.jsonl."""
    gold_by_id = _by_id(gold, "gold")
    gen_by_id = _by_id(generation, "generation")
    ext_by_id = _by_id(extractive, "extractive")
    if not (set(gold_by_id) == set(gen_by_id) == set(ext_by_id)):
        raise ValueError(
            "tập id không khớp: "
            f"chỉ có ở gold {sorted(set(gold_by_id) - set(gen_by_id) - set(ext_by_id))}, "
            f"thiếu ở sinh {sorted(set(gold_by_id) - set(gen_by_id))}, "
            f"thiếu ở trích xuất {sorted(set(gold_by_id) - set(ext_by_id))}, "
            f"thừa ở sinh/trích xuất {sorted((set(gen_by_id) | set(ext_by_id)) - set(gold_by_id))}"
        )
    rows = []
    for qid in sorted(gold_by_id):
        g, gen, ext = gold_by_id[qid], gen_by_id[qid], ext_by_id[qid]
        if bool(g["in_scope"]) != bool(gen["in_scope"]) or bool(g["in_scope"]) != bool(ext["in_scope"]):
            raise ValueError(f"{qid}: in_scope không khớp giữa gold và kết quả")
        if not (gen.get("question") == ext.get("question") == g["question"]):
            raise ValueError(f"{qid}: câu hỏi không khớp giữa gold và kết quả")
        if gen["sources"] != ext["sources"]:
            raise ValueError(f"{qid}: hai chế độ nhận danh sách đoạn truy hồi khác nhau")
        gen_answer = gen["answer"]
        gen_refused = is_refusal(gen_answer)
        gen_text = _CITATION_RE.sub("", gen_answer).strip()
        row = {
            "id": qid, "in_scope": bool(g["in_scope"]), "question": g["question"],
            "gold_answers": " | ".join(g["answers"]),
            "generation_answer": gen_answer, "generation_refused": gen_refused,
            "extractive_answer": ext["answer"], "extractive_refused": bool(ext["refusal"]),
            "both_refused": gen_refused and bool(ext["refusal"]),
            "generation_chars": len(gen_answer), "extractive_chars": len(ext["answer"]),
            "generation_seconds": round(gen["retrieval_seconds"] + gen["generation_seconds"], 3),
            "extractive_seconds": round(ext["retrieval_seconds"] + ext["extract_seconds"], 3),
            "first_gold_rank": gen["first_gold_rank"],
            "extractive_source_is_gold": ext.get("source_is_gold"),
        }
        if g["in_scope"]:
            # Câu từ chối không phải đáp án: F1 = 0, không để câu từ chối cố định ăn điểm token trùng ngẫu nhiên.
            row["generation_f1"] = 0.0 if gen_refused else round(f1_score(gen_text, g["answers"]) * 100, 2)
            row["extractive_f1"] = 0.0 if ext["refusal"] else round(f1_score(ext["answer"], g["answers"]) * 100, 2)
            row["extractive_em"] = False if ext["refusal"] else bool(exact_match_score(ext["answer"], g["answers"]))
            row["generation_contains_gold"] = any(
                _norm_contains(gen_text, a) for a in g["answers"]
            )
        else:
            row["generation_f1"] = row["extractive_f1"] = row["extractive_em"] = None
            row["generation_contains_gold"] = None
        rows.append(row)

    in_rows = [r for r in rows if r["in_scope"]]
    out_rows = [r for r in rows if not r["in_scope"]]

    def mean(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    summary = {
        "n_items": len(rows), "n_in_scope": len(in_rows), "n_out_of_scope": len(out_rows),
        "in_scope_refused": {
            "generation": sum(r["generation_refused"] for r in in_rows),
            "extractive": sum(r["extractive_refused"] for r in in_rows),
            "both": sum(r["both_refused"] for r in in_rows),
        },
        "out_of_scope_refused": {
            "generation": sum(r["generation_refused"] for r in out_rows),
            "extractive": sum(r["extractive_refused"] for r in out_rows),
            "both": sum(r["both_refused"] for r in out_rows),
        },
        "in_scope_f1_reference": {
            "generation": mean("generation_f1", in_rows), "extractive": mean("extractive_f1", in_rows),
        },
        "in_scope_extractive_em": round(100 * sum(r["extractive_em"] for r in in_rows) / len(in_rows), 2)
        if in_rows else None,
        "in_scope_generation_contains_gold": sum(bool(r["generation_contains_gold"]) for r in in_rows),
        "median_chars": {
            "generation": int(statistics.median(r["generation_chars"] for r in rows)),
            "extractive": int(statistics.median(r["extractive_chars"] for r in rows)),
        },
        "median_seconds_per_question": {
            "generation": _median([r["generation_seconds"] for r in rows]),
            "extractive": _median([r["extractive_seconds"] for r in rows]),
        },
        "max_seconds_per_question": {
            "generation": max(r["generation_seconds"] for r in rows),
            "extractive": max(r["extractive_seconds"] for r in rows),
        },
    }
    return {"summary": summary, "items": rows}


def _norm_contains(text: str, answer: str) -> bool:
    """Câu trả lời sinh có chứa nguyên đáp án gold (sau khi chuẩn hóa) hay không; chỉ là chỉ báo thô."""
    needle = normalize_answer(answer)
    return bool(needle) and needle in normalize_answer(text)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generation", required=True, help="rag_v1_dev_results.json hoặc prompt_ablation_dev_results.json")
    p.add_argument("--variant", help="biến thể của prompt_ablation_dev_results.json (ví dụ constrained)")
    p.add_argument("--extractive", required=True, help="extractive_dev_results.json")
    p.add_argument("--gold", default=str(ROOT / "data" / "gold" / "gold_dev.jsonl"))
    p.add_argument("--json", help="ghi tổng hợp và từng câu")
    p.add_argument("--csv", help="ghi từng câu")
    args = p.parse_args(argv)

    if args.variant == "unconstrained":
        print("[cảnh báo] biến thể unconstrained không được yêu cầu dùng câu từ chối cố định; "
              "cột từ chối ở đây thấp hơn thực tế, dùng nhãn chấm tay.", file=sys.stderr)
    gen_results = json.loads(Path(args.generation).read_text(encoding="utf-8"))
    ext_results = json.loads(Path(args.extractive).read_text(encoding="utf-8"))
    result = compare_modes(
        _read_jsonl(Path(args.gold)),
        load_generation_items(gen_results, args.variant),
        ext_results["items"],
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps({"inputs": {"generation": args.generation, "variant": args.variant,
                                   "extractive": args.extractive}, **result},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result["items"][0]))
            w.writeheader()
            w.writerows(result["items"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
