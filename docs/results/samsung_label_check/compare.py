"""So phiếu kiểm nhãn đã điền với nhãn của B (data/gold/samsung_queries.jsonl) và ghi báo cáo.

Chạy từ thư mục gốc repo:
    python docs/results/samsung_label_check/compare.py [--ref REF] [phieu.csv] [bao_cao.md]
REF là commit hoặc nhánh chứa nhãn của B (mặc định origin/main); mã băm commit đã giải
quyết được ghi vào báo cáo. Mặc định đọc phieu_kiem_nhan.csv và ghi bao_cao_kiem_nhan.md
cùng thư mục với script. chunk_map.json ánh xạ mã chunk ngắn của phiếu (C1..C9) sang id chunk.
"""
import csv
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def strip_accents(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip()


def yes_no(s):
    v = strip_accents(s or "")
    if v in ("co", "c", "yes", "y", "x", "true", "1"):
        return True
    if v in ("khong", "k", "no", "n", "false", "0"):
        return False
    return None


def toks(s):
    return re.findall(r"\w+", (s or "").lower())


def f1(a, b):
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return float(ta == tb)
    common = Counter(ta) & Counter(tb)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(ta), n / len(tb)
    return 2 * p * r / (p + r)


def formal_only(a, b):
    """Hai đáp án chỉ khác cách diễn đạt: tập token của một bên nằm trọn trong bên kia."""
    ta, tb = set(toks(a)), set(toks(b))
    return bool(ta) and bool(tb) and (ta <= tb or tb <= ta)


def main():
    args = sys.argv[1:]
    ref = "origin/main"
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1]
        del args[i:i + 2]
    sheet = Path(args[0]) if len(args) > 0 else HERE / "phieu_kiem_nhan.csv"
    out = Path(args[1]) if len(args) > 1 else HERE / "bao_cao_kiem_nhan.md"
    commit = subprocess.run(["git", "rev-parse", "--short=7", ref], cwd=ROOT, capture_output=True,
                            check=True, text=True).stdout.strip()
    cmap = json.load(open(HERE / "chunk_map.json", encoding="utf-8"))
    raw = subprocess.run(["git", "show", f"{commit}:data/gold/samsung_queries.jsonl"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    gold = {q["id"]: q for q in (json.loads(l) for l in raw.splitlines() if l.strip())}

    rows = list(csv.reader(open(sheet, encoding="utf-8-sig", newline="")))[1:]
    problems, stats = [], Counter()
    detail = []
    for r in rows:
        r = (r + [""] * 7)[:7]
        qid, question, ans_ok, chunks, answer, clear, note = [x.strip() for x in r]
        g = gold.get(qid)
        if g is None:
            problems.append((qid, "id không có trong nhãn của B"))
            continue
        flags, notes = [], []
        codes = {c.strip().upper() for c in re.split(r"[;,\s]+", chunks) if c.strip()}
        bad = [c for c in codes if c not in cmap]
        if not chunks:
            flags.append("CHƯA ĐIỀN chunk")
            stats["chua_dien"] += 1
        elif bad:
            flags.append(f"mã chunk lạ: {bad}")
        mine = {cmap[c] for c in codes if c in cmap}
        theirs = set(g["relevant_ids"])
        if chunks and not bad:
            if mine == theirs:
                stats["chunk_trung"] += 1
            elif mine < theirs:
                flags.append("C tìm ÍT chunk hơn B: B thừa " + ", ".join(sorted(theirs - mine)))
                stats["b_thua_chunk"] += 1
            elif mine > theirs:
                flags.append("C tìm NHIỀU chunk hơn B: B thiếu " + ", ".join(sorted(mine - theirs)))
                stats["b_thieu_chunk"] += 1
            elif mine & theirs:
                flags.append(f"chunk giao một phần: C={sorted(mine)} B={sorted(theirs)}")
                stats["chunk_giao"] += 1
            else:
                flags.append(f"chunk KHÁC HẲN: C={sorted(mine)} B={sorted(theirs)}")
                stats["chunk_khac"] += 1
        yn = yes_no(ans_ok)
        if yn is None:
            flags.append("chưa điền cột trả lời được từ tài liệu")
        elif yn != bool(g.get("in_scope", True)):
            flags.append(f"cột tra_loi_duoc_tu_tai_lieu lệch với in_scope của B: C={yn} B={g.get('in_scope')}")
            stats["in_scope_lech"] += 1
        if yes_no(clear) is False:
            flags.append("C: câu hỏi chưa rõ nghĩa / mơ hồ")
            stats["cau_mo_ho"] += 1
        score = f1(answer, g["answer"]) if answer else None
        if answer:
            stats["answer_f1_sum_n"] += 1
            stats["answer_f1_sum"] += score
            if score < 0.5:
                if formal_only(answer, g["answer"]):
                    notes.append(f"khác hình thức (F1={score:.2f}): C='{answer}' | B='{g['answer']}'")
                    stats["answer_hinh_thuc"] += 1
                else:
                    flags.append(f"đáp án khác nội dung (F1={score:.2f}): C='{answer}' | B='{g['answer']}'")
                    stats["answer_khac"] += 1
        elif chunks:
            flags.append("chưa điền đáp án")
        if note:
            flags.append("ghi chú C: " + note)
        detail.append((qid, question, flags, notes, g))
        if flags:
            stats["cau_co_van_de"] += 1

    n = len(rows)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# Báo cáo kiểm nhãn bộ 27 câu Samsung S24\n\nSo với nhãn của B ở commit `{commit}` (`{ref}`). Phiếu: `{sheet.name}`.\n\n")
        f.write("## Tổng hợp\n\n| Chỉ số | Giá trị |\n|---|---|\n")
        f.write(f"| Số câu trong phiếu | {n} |\n")
        f.write(f"| Chunk trùng hoàn toàn với B | {stats['chunk_trung']}/{n} |\n")
        f.write(f"| B ghi thừa chunk (C tìm ít hơn) | {stats['b_thua_chunk']} |\n")
        f.write(f"| B ghi thiếu chunk (C tìm nhiều hơn) | {stats['b_thieu_chunk']} |\n")
        f.write(f"| Chunk giao một phần / khác hẳn | {stats['chunk_giao']} / {stats['chunk_khac']} |\n")
        f.write(f"| Cột `tra_loi_duoc_tu_tai_lieu` (C) lệch với `in_scope` (B) | {stats['in_scope_lech']} |\n")
        f.write(f"| C đánh dấu câu hỏi mơ hồ | {stats['cau_mo_ho']} |\n")
        if stats["answer_f1_sum_n"]:
            f.write(f"| F1 token đáp án trung bình (C so với B) | {stats['answer_f1_sum'] / stats['answer_f1_sum_n']:.3f} |\n")
        f.write(f"| Đáp án khác nội dung (cần B xem lại) | {stats['answer_khac']} |\n")
        f.write(f"| Đáp án chỉ khác hình thức (F1 < 0.5, token của một bên nằm trong bên kia) | {stats['answer_hinh_thuc']} |\n")
        f.write(f"| Câu có ít nhất một điểm cần B xem lại | {stats['cau_co_van_de']}/{n} |\n\n")
        if stats["cau_co_van_de"]:
            f.write("## Các câu cần B xem lại\n\n")
            for qid, question, flags, notes, g in detail:
                if flags:
                    f.write(f"### {qid}\n\n- Câu hỏi: {question}\n- Nhãn B: `{', '.join(g['relevant_ids'])}`; đáp án: {g['answer']}\n")
                    for fl in flags:
                        f.write(f"- {fl}\n")
                    f.write("\n")
        if any(nt for *_, nt, _ in detail):
            f.write("## Khác biệt chỉ về hình thức (không cần B sửa)\n\n")
            for qid, question, flags, notes, g in detail:
                for nt in notes:
                    f.write(f"- {qid}: {nt}\n")
            f.write("\n")
        if problems:
            f.write("## Lỗi đầu vào\n\n" + "\n".join(f"- {a}: {b}" for a, b in problems) + "\n")
    print(f"Ghi {out}; {stats['cau_co_van_de']}/{n} câu cần xem lại")


if __name__ == "__main__":
    main()
