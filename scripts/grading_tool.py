"""Xuất bảng chấm mù và tổng hợp kết quả chấm ảo giác.

Sử dụng (từ thư mục gốc repo):
    python scripts/grading_tool.py export --split test --system b2=kq_b2.jsonl --system qwen=kq_qwen.jsonl \\
        --out-dir data/grading
    python scripts/grading_tool.py summarize --split test --dir data/grading \\
        --extractive b1 --extractive extractive [--json docs/results/grading_test.json]

`export` ghi `sheet_A.csv`, `sheet_B.csv`, `sheet_C.csv` (gửi cho từng người chấm) và `key.json`
(khóa ánh xạ mã mục -> hệ thống). `key.json` không được mở hoặc gửi cho người chấm trước khi
mọi bảng chấm được nộp. Mỗi tệp kết quả hệ thống là JSON Lines có khóa `id` và `answer`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    if _stream.encoding and _stream.encoding.lower() != "utf-8" and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from src.grading import (  # noqa: E402
    GRADERS, build_blind_sheets, agreement_by_group, apply_adjudication, list_disagreements, merge_grades, summarize,
)

GOLD_DIR = ROOT / "data" / "gold"
SEED = 2026
FIELDS = ["code", "question", "gold_answers", "source", "answer", "label", "note"]


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(split: str, gold_dir: str | None = None):
    splits = ["dev", "test"] if split == "all" else [split]
    base = Path(gold_dir) if gold_dir else GOLD_DIR
    return [r for s in splits for r in read_jsonl(base / f"gold_{s}.jsonl")]


def other_split_ids(split: str, gold_dir: str | None = None) -> set:
    """Id gold của split còn lại, để phân biệt dòng thuộc split khác với id lạ."""
    base = Path(gold_dir) if gold_dir else GOLD_DIR
    paths = [base / f"gold_{s}.jsonl" for s in ("dev", "test") if split not in (s, "all")]
    return {r["id"] for p in paths if p.exists() for r in read_jsonl(p)}


def resolve_seed(seed, split):
    """Seed mặc định (SEED) công khai nên chỉ dùng cho split dev; split có test cần `--seed` riêng, không công bố."""
    if split == "dev":
        return SEED if seed is None else seed
    if seed is None:
        raise ValueError(f"split {split} cần --seed riêng (không công bố); không có giá trị mặc định")
    if seed == SEED:
        raise ValueError(f"seed {SEED} là seed mặc định công khai; chọn --seed khác cho split {split}")
    return seed


def cmd_export(args) -> int:
    try:
        seed = resolve_seed(args.seed, args.split)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    gold = load_gold(args.split, args.gold_dir)
    ids = {g["id"] for g in gold}
    other_ids = other_split_ids(args.split, args.gold_dir)
    results = {}
    for spec in args.system:
        name, _, path = spec.partition("=")
        if not path:
            print(f"--system cần dạng ten=duong_dan: {spec}", file=sys.stderr)
            return 1
        if name in results:
            print(f"tên hệ thống trùng: {name}", file=sys.stderr)
            return 1
        rows = read_jsonl(path)
        # File chạy cả 100 câu (ví dụ B2) được lọc theo split; id không có trong gold nào là lỗi đầu vào.
        unknown = sorted({str(r.get("id")) for r in rows if r.get("id") not in ids | other_ids})
        if unknown:
            print(f"[lỗi] {name}: {len(unknown)} id không có trong gold ({', '.join(unknown[:10])})", file=sys.stderr)
            return 1
        results[name] = [r for r in rows if r["id"] in ids]
        if len(rows) > len(results[name]):
            print(f"[chú ý] {name}: bỏ {len(rows) - len(results[name])} dòng thuộc split khác {args.split}", file=sys.stderr)
        # Câu từ chối thật có văn bản cố định; rỗng hoặc có `error` là lần chạy lỗi, không phải từ chối.
        bad = sorted(r["id"] for r in results[name] if not (r.get("answer") or "").strip() or r.get("error"))
        if bad:
            msg = f"{name}: {len(bad)} câu trả lời rỗng hoặc có trường error ({', '.join(bad[:10])}{'...' if len(bad) > 10 else ''})"
            if not args.allow_empty:
                print(f"[lỗi] {msg}; chạy lại các câu này trước khi xuất (hoặc --allow-empty, kết quả tạm)", file=sys.stderr)
                return 1
            print(f"[cảnh báo] {msg}", file=sys.stderr)
    sheets, key = build_blind_sheets(gold, results, seed=seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for grader, rows in sheets.items():
        with open(out / f"sheet_{grader}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    n_second = sum(1 for k in key.values() if k["second"])
    print(f"{len(key)} mục chấm ({len(results)} hệ thống × {len(gold)} câu); "
          + ", ".join(f"{g}: {len(r)} dòng" for g, r in sheets.items())
          + f"; {n_second} mục được chấm lại. Đã ghi {out}")
    return 0


def load_sheets(directory: Path):
    sheets = {}
    for g in GRADERS:
        p = directory / f"sheet_{g}.csv"
        if p.exists():
            try:
                with open(p, encoding="utf-8-sig", newline="") as f:
                    sheets[g] = list(csv.DictReader(f))
            except UnicodeDecodeError as exc:
                raise SystemExit(f"{p.name} không phải UTF-8; lưu lại ở dạng CSV UTF-8 ({exc.reason})")
    return sheets


def cmd_summarize(args) -> int:
    gold = load_gold(args.split, args.gold_dir)
    directory = Path(args.dir)
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    primary, pairs, problems = merge_grades(load_sheets(directory), key, gold)
    for code, msg in problems[:30]:
        print(f"[vấn đề] {code}: {msg}")
    if problems:
        print(f"{len(problems)} vấn đề; bỏ qua các mục lỗi khi tổng hợp.")
    adjusted_rows = []
    if args.adjudication:
        with open(args.adjudication, encoding="utf-8-sig", newline="") as f:
            adjusted_rows = list(csv.DictReader(f))
    labels = apply_adjudication(primary, adjusted_rows, key, gold)
    if adjusted_rows:
        print(f"Tỷ lệ theo hệ thống dùng nhãn sau hiệu chỉnh ({len(adjusted_rows)} mục); "
              "kappa và bất đồng tính trên nhãn chấm mù.")
    summary = summarize(labels, key, gold, extractive_systems=args.extractive)
    kappa = agreement_by_group(pairs, key, extractive_systems=args.extractive)
    disagreements = list_disagreements(pairs, key)
    for system, s in summary.items():
        def f(x):
            return "n/a" if x is None else f"{100 * x['estimate']:.1f}% [{100 * x['low']:.1f}, {100 * x['high']:.1f}]"
        print(f"\n== {system}: n={s['n']} (trong phạm vi {s['n_in_scope']}, ngoài {s['n_out_of_scope']})")
        print(f"  đúng {f(s['dung'])} | đúng một phần {f(s['dung_mot_phan'])}")
        print(f"  ảo giác {f(s['hallucination'])}" + (f" (số câu sai: {s['wrong_count']})" if 'wrong_count' in s else ""))
        print(f"  từ chối đúng {f(s['tu_choi_dung'])} | từ chối sai {f(s['tu_choi_sai'])}")
    print(f"\nkappa 5 nhãn trên {kappa['all']['n_pairs']} cặp: {kappa['all']['kappa_5_labels']}"
          + (" (gộp hai nhóm có nghĩa `sai_bia` khác nhau; diễn giải theo từng nhóm bên dưới)" if args.extractive else ""))
    print(f"  cấu hình sinh ({kappa['generative']['n_pairs']} cặp): 5 nhãn = {kappa['generative']['kappa_5_labels']}, "
          f"ảo giác (nhị phân) = {kappa['generative']['kappa_hallucination']}")
    print(f"  cấu hình trích xuất ({kappa['extractive']['n_pairs']} cặp): 5 nhãn = {kappa['extractive']['kappa_5_labels']}")
    print(f"{len(disagreements)}/{len(pairs)} mục bất đồng giữa lượt chính và lượt hai:")
    for d in disagreements:
        print(f"  {d['code']} ({d['system']}, {d['id']}): chính = {d['primary']}, lần hai = {d['second']}")
    if args.json and problems and not args.allow_incomplete:
        print("Không ghi --json vì còn mục lỗi hoặc thiếu nhãn; dùng --allow-incomplete để ghi kết quả tạm.")
    elif args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        result = {"systems": summary, "agreement": kappa, "disagreements": disagreements, "problems": len(problems)}
        if adjusted_rows:
            result["adjudication"] = adjusted_rows
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return 1 if problems else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--split", choices=["dev", "test", "all"], default="test")
    e.add_argument("--system", action="append", required=True, metavar="TEN=DUONG_DAN")
    e.add_argument("--out-dir", default=str(ROOT / "data" / "grading"))
    e.add_argument("--seed", type=int, default=None,
                   help=f"bắt buộc với split test/all (không dùng {SEED}, seed công khai); dev mặc định {SEED}")
    e.add_argument("--allow-empty", action="store_true",
                   help="cho xuất khi có câu trả lời rỗng hoặc có error (kết quả tạm, không dùng để báo cáo)")
    e.add_argument("--gold-dir")
    e.set_defaults(fn=cmd_export)
    s = sub.add_parser("summarize")
    s.add_argument("--split", choices=["dev", "test", "all"], default="test")
    s.add_argument("--dir", default=str(ROOT / "data" / "grading"))
    s.add_argument("--extractive", action="append", default=[], help="hệ thống trích xuất (ảo giác: không áp dụng)")
    s.add_argument("--json")
    s.add_argument("--adjudication", help="CSV nhãn hiệu chỉnh sau khi mở khóa; phiếu chấm mù giữ nguyên")
    s.add_argument("--allow-incomplete", action="store_true",
                   help="vẫn ghi --json khi còn mục lỗi hoặc thiếu nhãn (kết quả tạm, không dùng để báo cáo)")
    s.add_argument("--gold-dir")
    s.set_defaults(fn=cmd_summarize)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
