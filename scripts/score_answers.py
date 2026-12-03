"""Chỉ số tự động của Bảng 3: EM/F1 trên câu trong phạm vi, số câu từ chối bằng câu cố định, số câu lẫn CJK.

Sử dụng (từ thư mục gốc repo), mỗi `--system` là file JSON Lines có khóa `id` và `answer`:
    python scripts/score_answers.py --split test --system b1=duong_dan --system b2=duong_dan [--json file]

Cách tính: số nguồn `[n]` được bỏ trước khi so; câu từ chối cố định coi là câu trả lời rỗng; EM/F1 lấy
trung bình trên các câu trong phạm vi. Với câu sinh bằng LLM, EM/F1 chỉ để tham khảo (kế hoạch, mục 3.4).
Từ chối diễn đạt khác câu cố định không được nhận ra ở đây; số liệu từ chối chính thức lấy từ chấm tay.
`all_em`/`all_f1` tính trên mọi câu (câu ngoài phạm vi có đáp án đúng là rỗng), dùng để đối chiếu với B1 của A.

Chạy sau khi đã nộp xong phiếu chấm mù, để người chấm không biết trước chất lượng của từng cấu hình.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate import has_cjk, is_refusal  # noqa: E402
from src.qa_metrics import exact_match_score, f1_score  # noqa: E402

GOLD_DIR = ROOT / "data" / "gold"
_CITATION_RE = re.compile(r"\s*\[\d+\]")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_system(gold: list[dict], rows: list[dict]) -> dict:
    """Chấm tự động một cấu hình. `rows` có thể chứa thêm id ngoài split (ví dụ file B2 đủ 100 câu)."""
    by_id: dict[str, str] = {}
    wanted = {g["id"] for g in gold}
    for r in rows:
        if r["id"] not in wanted:
            continue
        if r["id"] in by_id:
            raise ValueError(f"id {r['id']} xuất hiện nhiều lần")
        if r.get("error") or not (r.get("answer") or "").strip():
            raise ValueError(f"id {r['id']}: câu trả lời rỗng hoặc có error")
        by_id[r["id"]] = r["answer"]
    missing = sorted(wanted - set(by_id))
    if missing:
        raise ValueError(f"thiếu {len(missing)} câu: {missing[:10]}")

    scored, n_refusal_in, n_refusal_out, n_cjk = [], 0, 0, 0
    for g in gold:
        answer = by_id[g["id"]]
        refused = is_refusal(answer)
        n_cjk += has_cjk(answer)
        if refused:
            n_refusal_in += bool(g["in_scope"])
            n_refusal_out += not g["in_scope"]
        prediction = "" if refused else _CITATION_RE.sub("", answer)
        refs = g["answers"] if g["in_scope"] else [""]
        scored.append((bool(g["in_scope"]), float(exact_match_score(prediction, refs)), f1_score(prediction, refs)))

    def mean(values):
        return round(100 * sum(values) / len(values), 2) if values else None

    in_scope = [s for s in scored if s[0]]
    return {
        "n": len(scored), "n_in_scope": len(in_scope), "n_out_of_scope": len(scored) - len(in_scope),
        "em": mean([s[1] for s in in_scope]), "f1": mean([s[2] for s in in_scope]),
        "all_em": mean([s[1] for s in scored]), "all_f1": mean([s[2] for s in scored]),
        "fixed_refusal_in_scope": n_refusal_in, "fixed_refusal_out_of_scope": n_refusal_out, "cjk": n_cjk,
    }


def main(argv=None) -> int:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--system", action="append", required=True, metavar="TEN=DUONG_DAN")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    gold = read_jsonl(GOLD_DIR / f"gold_{args.split}.jsonl")
    out = {}
    for spec in args.system:
        name, _, path = spec.partition("=")
        if not path or name in out:
            raise SystemExit(f"--system cần dạng ten=duong_dan, tên không trùng: {spec}")
        out[name] = score_system(gold, read_jsonl(path))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
