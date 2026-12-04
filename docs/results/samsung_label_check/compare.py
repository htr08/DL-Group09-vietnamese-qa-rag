"""So phiếu kiểm nhãn đã điền với nhãn của B (data/gold/samsung_queries.jsonl) và ghi báo cáo.

Chạy từ thư mục gốc repo:
    python docs/results/samsung_label_check/compare.py [--ref REF] [phieu.csv] [bao_cao.md]
REF là commit hoặc nhánh chứa nhãn của B (mặc định origin/main); mã băm commit đã giải
quyết được ghi vào báo cáo. Mặc định đọc phieu_kiem_nhan.csv và ghi bao_cao_kiem_nhan.md
cùng thư mục với script. chunk_map.json ánh xạ mã chunk ngắn của phiếu (C1..C9) sang id chunk.

Trước khi tạo báo cáo, script kiểm tra phiếu có đủ và đúng tập id của gold (không thiếu, không trùng,
không thừa), cột `cau_hoi` khớp câu hỏi của gold và các cột bắt buộc đã được điền. Có lỗi đầu vào thì
thoát với mã 2 và không ghi báo cáo. Test: tests/test_samsung_label_check.py.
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


def norm_text(s):
    return " ".join(toks(s))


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


def _drop_parentheses(s):
    return re.sub(r"\([^)]*\)", " ", s or "")


def formal_only(a, b):
    """Gợi ý: bỏ phần trong ngoặc của một bên thì hai bên có cùng tập token.

    Chỉ là gợi ý cho người xem, không dùng để loại cặp khỏi danh sách: phần trong ngoặc có thể mang
    thông tin thật (ví dụ "No (eSIM supported)" so với "No").
    """
    ta, tb = set(toks(a)), set(toks(b))
    if not ta or not tb:
        return False
    return ta == set(toks(_drop_parentheses(b))) or tb == set(toks(_drop_parentheses(a)))


def is_blank(row):
    """Dòng trống hoàn toàn (bảng tính thường để lại ở cuối file) được bỏ qua."""
    return not any(c.strip() for c in row)


def check_ids(rows, gold):
    """Đối chiếu tập id của phiếu với gold; trả về danh sách lỗi (id rỗng, thiếu, trùng, thừa)."""
    # Số dòng tính theo file CSV (dòng 1 là tiêu đề).
    no_id = [n for n, r in enumerate(rows, start=2) if not is_blank(r) and not r[0].strip()]
    ids = [r[0].strip() for r in rows if r and r[0].strip()]
    dup = sorted(i for i, c in Counter(ids).items() if c > 1)
    missing = sorted(set(gold) - set(ids))
    extra = sorted(set(ids) - set(gold))
    errors = []
    if no_id:
        errors.append(f"phiếu có dòng có nội dung nhưng id rỗng: dòng {no_id}")
    if missing:
        errors.append(f"phiếu thiếu id của gold: {missing}")
    if dup:
        errors.append(f"phiếu có id trùng: {dup}")
    if extra:
        errors.append(f"phiếu có id không có trong gold: {extra}")
    return errors


def analyze(rows, gold, cmap):
    """Trả về (stats, detail, problems). `rows` là các dòng CSV (không gồm tiêu đề)."""
    problems, stats, detail = [], Counter(), []
    for r in rows:
        r = (r + [""] * 7)[:7]
        qid, question, ans_ok, chunks, answer, clear, note = [x.strip() for x in r]
        g = gold.get(qid)
        if g is None:
            problems.append((qid, "id không có trong nhãn của B"))
            continue
        flags = []
        if norm_text(question) != norm_text(g.get("question", "")):
            flags.append(f"cột cau_hoi khác câu hỏi của gold: phiếu='{question}' | gold='{g.get('question')}'")
            stats["cau_hoi_lech"] += 1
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
            flags.append("chưa điền cột tra_loi_duoc_tu_tai_lieu")
            stats["chua_dien"] += 1
        elif yn != bool(g.get("in_scope", True)):
            flags.append(f"cột tra_loi_duoc_tu_tai_lieu lệch với in_scope của B: C={yn} B={g.get('in_scope')}")
            stats["in_scope_lech"] += 1
        cl = yes_no(clear)
        if cl is None:
            flags.append("chưa điền cột cau_hoi_ro_nghia")
            stats["chua_dien"] += 1
        elif cl is False:
            flags.append("C: câu hỏi chưa rõ nghĩa / mơ hồ")
            stats["cau_mo_ho"] += 1
        score = f1(answer, g["answer"]) if answer else None
        if answer:
            stats["answer_f1_sum_n"] += 1
            stats["answer_f1_sum"] += score
            if norm_text(answer) != norm_text(g["answer"]):
                # Mọi cặp khác nhau đều phải được người xem; không dùng ngưỡng F1 để bỏ qua.
                hint = "; chỉ khác phần trong ngoặc, vẫn cần người xác nhận" if formal_only(answer, g["answer"]) else ""
                flags.append(f"đáp án khác nhau (F1={score:.2f}{hint}): C='{answer}' | B='{g['answer']}'")
                stats["answer_khac"] += 1
        else:
            flags.append("chưa điền đáp án")
            stats["chua_dien"] += 1
        if note:
            flags.append("ghi chú C: " + note)
        detail.append((qid, question, flags, g))
        if flags:
            stats["cau_co_van_de"] += 1
    return stats, detail, problems


def render(stats, detail, n, commit, ref, sheet_name):
    out = [f"# Báo cáo kiểm nhãn bộ 27 câu Samsung S24\n\nSo với nhãn của B ở commit `{commit}` (`{ref}`). "
           f"Phiếu: `{sheet_name}`.\n\n",
           "## Tổng hợp\n\n| Chỉ số | Giá trị |\n|---|---|\n",
           f"| Số câu trong phiếu | {n} |\n",
           f"| Chunk trùng hoàn toàn với B | {stats['chunk_trung']}/{n} |\n",
           f"| B ghi thừa chunk (C tìm ít hơn) | {stats['b_thua_chunk']} |\n",
           f"| B ghi thiếu chunk (C tìm nhiều hơn) | {stats['b_thieu_chunk']} |\n",
           f"| Chunk giao một phần / khác hẳn | {stats['chunk_giao']} / {stats['chunk_khac']} |\n",
           f"| Cột `tra_loi_duoc_tu_tai_lieu` (C) lệch với `in_scope` (B) | {stats['in_scope_lech']} |\n",
           f"| C đánh dấu câu hỏi mơ hồ | {stats['cau_mo_ho']} |\n"]
    if stats["answer_f1_sum_n"]:
        out.append(f"| F1 token đáp án trung bình (C so với B) | "
                   f"{stats['answer_f1_sum'] / stats['answer_f1_sum_n']:.3f} |\n")
    out.append(f"| Đáp án có văn bản khác nhau (người xác nhận khác hình thức hay khác nội dung) | {stats['answer_khac']} |\n")
    out.append(f"| Câu có ít nhất một điểm cần B xem lại | {stats['cau_co_van_de']}/{n} |\n\n")
    if stats["cau_co_van_de"]:
        out.append("## Các câu cần B xem lại\n\n")
        for qid, question, flags, g in detail:
            if flags:
                out.append(f"### {qid}\n\n- Câu hỏi: {question}\n- Nhãn B: `{', '.join(g['relevant_ids'])}`; "
                           f"đáp án: {g['answer']}\n")
                out.extend(f"- {fl}\n" for fl in flags)
                out.append("\n")
    return "".join(out)


def main():
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252 không in được tiếng Việt
        if (stream.encoding or "").lower() != "utf-8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    ref = "origin/main"
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1]
        del args[i:i + 2]
    sheet = Path(args[0]) if len(args) > 0 else HERE / "phieu_kiem_nhan.csv"
    out = Path(args[1]) if len(args) > 1 else HERE / "bao_cao_kiem_nhan.md"
    commit = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=ROOT, capture_output=True,
                            check=True, text=True).stdout.strip()
    cmap = json.load(open(HERE / "chunk_map.json", encoding="utf-8"))
    raw = subprocess.run(["git", "show", f"{commit}:data/gold/samsung_queries.jsonl"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    gold = {q["id"]: q for q in (json.loads(l) for l in raw.splitlines() if l.strip())}

    rows = list(csv.reader(open(sheet, encoding="utf-8-sig", newline="")))[1:]
    errors = check_ids(rows, gold)
    rows = [r for r in rows if not is_blank(r)]
    if errors:
        print("Lỗi đầu vào, không ghi báo cáo:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 2
    stats, detail, problems = analyze(rows, gold, cmap)
    if problems:
        print("Lỗi đầu vào, không ghi báo cáo:\n- " + "\n- ".join(f"{a}: {b}" for a, b in problems), file=sys.stderr)
        return 2
    out.write_text(render(stats, detail, len(rows), commit, ref, sheet.name), encoding="utf-8")
    print(f"Ghi {out}; {stats['cau_co_van_de']}/{len(rows)} câu cần xem lại")
    return 0


if __name__ == "__main__":
    sys.exit(main())
