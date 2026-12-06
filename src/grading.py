"""Chấm tay ảo giác theo giao thức chấm mù (docs/hallucination_protocol.md).

Quy trình: trộn câu trả lời của mọi cấu hình, ẩn tên hệ thống, chia câu hỏi cho ba người chấm,
chọn khoảng 30% câu trả lời để người kế chấm lại, sau đó tổng hợp tỷ lệ và Cohen's kappa.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from src.metrics import bootstrap_ci

LABELS = ("dung", "dung_mot_phan", "sai_bia", "tu_choi_dung", "tu_choi_sai")
GRADERS = ("A", "B", "C")
# Người chấm lại phần của người chấm chính: A chấm lại phần của B, B của C, C của A.
SECOND_GRADER = {"B": "A", "C": "B", "A": "C"}
RECHECK_FRACTION = 0.3


def _gold_by_id(gold: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Dựng từ điển gold theo id; từ chối id trùng vì dict sẽ âm thầm bỏ một dòng."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for g in gold:
        if g["id"] in by_id:
            raise ValueError(f"gold có id trùng: {g['id']}")
        by_id[g["id"]] = g
    return by_id


def assign_questions(question_ids: Iterable[str], seed: int) -> dict[str, str]:
    """Chia câu hỏi cho ba người chấm chính theo vòng tròn sau khi trộn (mỗi người khoảng 1/3)."""
    ids = sorted(set(question_ids))
    random.Random(seed).shuffle(ids)
    return {qid: GRADERS[i % len(GRADERS)] for i, qid in enumerate(ids)}


def build_blind_sheets(
    gold: Sequence[Mapping[str, Any]],
    results: Mapping[str, Sequence[Mapping[str, Any]]],
    seed: int,
    recheck_fraction: float = RECHECK_FRACTION,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Dựng bảng chấm của từng người và khóa ánh xạ.

    Args:
        gold: các dòng gold (id, question, in_scope, article, clause, answers).
        results: tên hệ thống -> danh sách {id, answer}; mỗi id xuất hiện đúng một lần và phải có
            khóa `answer`; câu trả lời rỗng hoặc None được giữ là chuỗi rỗng.
        seed: hạt giống cho việc chia câu hỏi, trộn dòng và chọn câu chấm lại.
        recheck_fraction: tỉ lệ câu hỏi (không phải mục) của mỗi người chấm chính được chấm lại.
            Chọn theo câu hỏi, và câu được chọn có đủ câu trả lời của mọi hệ thống trong bảng của
            người chấm lại, nên số dòng theo câu hỏi không cho biết mục nào là chấm lại.

    Returns:
        (bảng chấm theo người chấm, khóa). Bảng chỉ chứa mã mục, câu hỏi, đáp án gold và câu
        trả lời; khóa ánh xạ mã mục -> hệ thống, câu hỏi, người chấm chính, người chấm lại.
    """
    rng = random.Random(seed)
    gold_by_id = _gold_by_id(gold)
    assignment = assign_questions(gold_by_id, seed)

    items: list[dict[str, Any]] = []
    for system in sorted(results):
        seen: set[str] = set()
        for r in results[system]:
            if r["id"] not in gold_by_id:
                raise KeyError(f"{system}: id {r['id']} không có trong gold")
            if r["id"] in seen:
                raise ValueError(f"{system}: id {r['id']} xuất hiện nhiều lần")
            if "answer" not in r:
                raise ValueError(f"{system}: dòng id {r['id']} thiếu khóa 'answer'")
            seen.add(r["id"])
            items.append({"system": system, "qid": r["id"], "answer": (r["answer"] or "").strip()})
    missing = {s: sorted(set(gold_by_id) - {r["id"] for r in rs}) for s, rs in results.items()}
    missing = {s: m for s, m in missing.items() if m}
    if missing:
        raise ValueError(f"hệ thống thiếu câu trả lời: { {s: len(m) for s, m in missing.items()} }")

    rng.shuffle(items)
    codes = [f"X{i + 1:04d}" for i in range(len(items))]
    rng.shuffle(codes)
    key: dict[str, dict[str, Any]] = {}
    for code, it in zip(codes, items):
        it["code"] = code
        it["primary"] = assignment[it["qid"]]
        key[code] = {"system": it["system"], "id": it["qid"], "primary": it["primary"], "second": None}

    # Chọn khoảng 30% câu hỏi của từng người chấm chính; mọi câu trả lời của câu đó được chấm lại.
    questions_of: dict[str, list[str]] = {g: [] for g in GRADERS}
    for qid in sorted(assignment):
        questions_of[assignment[qid]].append(qid)
    rechecked: dict[str, str] = {}
    for primary, qids in questions_of.items():
        for qid in rng.sample(qids, round(recheck_fraction * len(qids))):
            rechecked[qid] = SECOND_GRADER[primary]
    for it in items:
        key[it["code"]]["second"] = rechecked.get(it["qid"])

    sheets: dict[str, list[dict[str, Any]]] = {g: [] for g in GRADERS}
    for it in items:
        k = key[it["code"]]
        g = gold_by_id[it["qid"]]
        row = {
            "code": it["code"],
            "question": g["question"],
            "gold_answers": " | ".join(g.get("answers") or []),
            "source": _source_code(g),
            "answer": it["answer"],
            "label": "",
            "note": "",
        }
        k["digest"] = row_digest(row["question"], row["gold_answers"], row["source"], row["answer"])
        sheets[k["primary"]].append(row)
        if k["second"]:
            sheets[k["second"]].append(dict(row))
    for rows in sheets.values():
        rng.shuffle(rows)
    return sheets, key


def row_digest(question: Any, gold_answers: Any, source: Any, answer: Any) -> str:
    """Mã băm nội dung một dòng phiếu (câu hỏi, đáp án gold, nguồn, câu trả lời), để phát hiện phiếu bị sửa sau khi xuất."""
    parts = [(p if isinstance(p, str) else "").replace("\r\n", "\n").strip() for p in (question, gold_answers, source, answer)]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def _source_code(g: Mapping[str, Any]) -> str:
    if not g.get("in_scope"):
        return "ngoài phạm vi"
    return f"D{g['article']}" if g.get("clause") is None else f"D{g['article']}.K{g['clause']}"


def check_grade(label: str, in_scope: bool) -> None:
    """Kiểm tra nhãn hợp lệ và nhất quán với phạm vi của câu hỏi."""
    if label not in LABELS:
        raise ValueError(f"nhãn không hợp lệ: {label!r} (cần một trong {LABELS})")
    if label == "tu_choi_dung" and in_scope:
        raise ValueError("tu_choi_dung chỉ dùng cho câu ngoài phạm vi")
    if label == "tu_choi_sai" and not in_scope:
        raise ValueError("tu_choi_sai chỉ dùng cho câu trong phạm vi")
    if label in ("dung", "dung_mot_phan") and not in_scope:
        raise ValueError("câu ngoài phạm vi không thể gắn dung/dung_mot_phan; trả lời thay vì từ chối là sai_bia")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa giữa hai chuỗi nhãn; None nếu không có mục hoặc kỳ vọng ngẫu nhiên bằng 1."""
    if len(a) != len(b):
        raise ValueError("hai chuỗi nhãn khác độ dài")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / (n * n)
    if expected == 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def _check_key_coverage(key: Mapping[str, Mapping[str, Any]], gold_ids: set[str]) -> None:
    """Mỗi hệ thống trong khóa phải có đúng một mục cho mỗi câu của gold.

    Chỉ so hợp id của cả khóa thì một hệ thống thiếu câu vẫn lọt khi hệ thống khác còn đủ.
    """
    counts = Counter((k["system"], k["id"]) for k in key.values())
    duplicated = sorted(pair for pair, n in counts.items() if n > 1)
    if duplicated:
        raise ValueError(f"khóa có cặp (hệ thống, id) trùng: {duplicated[:5]}")
    ids_of: dict[str, set[str]] = {}
    for system, qid in counts:
        ids_of.setdefault(system, set()).add(qid)
    bad = [f"{s}: thừa {len(ids - gold_ids)}, thiếu {len(gold_ids - ids)}"
           for s, ids in sorted(ids_of.items()) if ids != gold_ids]
    if bad or not ids_of:
        raise ValueError(f"tập câu hỏi của khóa không khớp gold ({'; '.join(bad) or 'khóa rỗng'}); kiểm tra --split")


def merge_grades(
    sheets: Mapping[str, Sequence[Mapping[str, Any]]],
    key: Mapping[str, Mapping[str, Any]],
    gold: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Gộp nhãn đã điền của các bảng.

    Returns:
        (nhãn chính theo mã mục, các bộ ba (mã mục, nhãn chính, nhãn lần hai) để tính kappa và liệt kê
        bất đồng, danh sách cảnh báo/lỗi).
    """
    in_scope = {i: bool(g["in_scope"]) for i, g in _gold_by_id(gold).items()}
    _check_key_coverage(key, set(in_scope))
    primary: dict[str, str] = {}
    second: dict[str, str] = {}
    problems: list[tuple[str, str]] = []
    seen_codes: set[tuple[str, str]] = set()
    for grader, rows in sheets.items():
        for row in rows:
            if "code" not in row or "label" not in row:
                raise ValueError(
                    f"bảng của người chấm {grader} thiếu cột code/label; kiểm tra dấu phân cách (cần dấu phẩy) "
                    "và lưu lại ở dạng CSV UTF-8"
                )
            code, label = row["code"], (row.get("label") or "").strip().lower()
            k = key.get(code)
            if k is None:
                problems.append((code, "mã không có trong khóa"))
                continue
            if grader not in (k["primary"], k["second"]):
                problems.append((code, f"mã không thuộc phần của người chấm {grader}"))
                continue
            if (grader, code) in seen_codes:
                problems.append((code, f"mã xuất hiện nhiều lần trong bảng của người chấm {grader}"))
                continue
            digest = k.get("digest")
            if digest is not None and digest != row_digest(
                row.get("question"), row.get("gold_answers"), row.get("source"), row.get("answer")
            ):
                problems.append((code, f"nội dung phiếu của người chấm {grader} khác lúc xuất (question, gold_answers, source hoặc answer bị sửa)"))
                continue
            seen_codes.add((grader, code))
            if not label:
                problems.append((code, f"người chấm {grader} chưa điền nhãn"))
                continue
            try:
                check_grade(label, in_scope[k["id"]])
            except ValueError as exc:
                problems.append((code, str(exc)))
                continue
            if grader == k["primary"]:
                primary[code] = label
            elif grader == k["second"]:
                second[code] = label
    for code, k in key.items():
        if code not in primary:
            problems.append((code, "thiếu nhãn của người chấm chính"))
        if k["second"] and code not in second:
            problems.append((code, "thiếu nhãn của người chấm lại"))
    pairs = [(c, primary[c], second[c]) for c in sorted(second) if c in primary]
    return primary, pairs, problems


ADJUDICATION_FIELDS = ("code", "id", "system", "label_blind", "label_adjusted", "reason")


def apply_adjudication(
    primary: Mapping[str, str],
    rows: Sequence[Mapping[str, Any]],
    key: Mapping[str, Mapping[str, Any]],
    gold: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Nhãn chính sau hiệu chỉnh; không sửa `primary` và phiếu chấm mù.

    Mỗi dòng phải khớp khóa (mã, hệ thống, id) và nhãn chấm mù đang có, đổi sang một nhãn khác hợp lệ
    và nêu lý do. Sai bất kỳ điều kiện nào thì dừng, không áp dụng một phần.
    """
    in_scope = {g["id"]: bool(g["in_scope"]) for g in gold}
    out = dict(primary)
    seen: set[str] = set()
    for row in rows:
        missing = [f for f in ADJUDICATION_FIELDS if not (row.get(f) or "").strip()]
        if missing:
            raise ValueError(f"bảng hiệu chỉnh: mục {row.get('code')!r} thiếu {missing}")
        code = row["code"]
        k = key.get(code)
        if k is None or code not in primary:
            raise ValueError(f"bảng hiệu chỉnh: mã {code!r} không có trong khóa hoặc chưa có nhãn chấm mù")
        if code in seen:
            raise ValueError(f"bảng hiệu chỉnh: mã {code} lặp lại")
        seen.add(code)
        if (row["system"], row["id"]) != (k["system"], k["id"]):
            raise ValueError(f"bảng hiệu chỉnh: {code} ghi sai hệ thống hoặc id câu hỏi")
        if row["label_blind"] != primary[code]:
            raise ValueError(f"bảng hiệu chỉnh: {code} ghi nhãn chấm mù {row['label_blind']}, phiếu là {primary[code]}")
        if row["label_adjusted"] == primary[code]:
            raise ValueError(f"bảng hiệu chỉnh: {code} không đổi nhãn")
        check_grade(row["label_adjusted"], in_scope[k["id"]])
        out[code] = row["label_adjusted"]
    return out


def list_disagreements(
    pairs: Iterable[tuple[str, str, str]], key: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Các mục mà nhãn chính và nhãn lần hai khác nhau, kèm hệ thống và id câu hỏi lấy từ khóa."""
    return [
        {"code": code, "system": key[code]["system"], "id": key[code]["id"], "primary": a, "second": b}
        for code, a, b in pairs if a != b
    ]


def agreement_by_group(
    pairs: Sequence[tuple[str, str, str]],
    key: Mapping[str, Mapping[str, Any]],
    extractive_systems: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """Cohen's kappa theo nhóm cấu hình.

    `sai_bia` của cấu hình trích xuất nghĩa là trả lời sai (span nằm trong đoạn truy hồi), không phải ảo giác,
    nên kappa nhị phân ảo giác chỉ tính cho cấu hình sinh.
    """
    extractive = set(extractive_systems)
    gen = [p for p in pairs if key[p[0]]["system"] not in extractive]
    ext = [p for p in pairs if key[p[0]]["system"] in extractive]

    def five(ps):
        return {"n_pairs": len(ps), "kappa_5_labels": cohen_kappa([a for _, a, _ in ps], [b for _, _, b in ps])}

    return {
        "all": five(list(pairs)),
        "generative": {**five(gen), "kappa_hallucination": cohen_kappa(
            [str(a == "sai_bia") for _, a, _ in gen], [str(b == "sai_bia") for _, _, b in gen])},
        "extractive": five(ext),
    }


def summarize(
    primary: Mapping[str, str],
    key: Mapping[str, Mapping[str, Any]],
    gold: Sequence[Mapping[str, Any]],
    extractive_systems: Iterable[str] = (),
    n_resamples: int = 2000,
) -> dict[str, dict[str, Any]]:
    """Tỷ lệ theo hệ thống, kèm bootstrap CI 95% theo câu hỏi.

    Ảo giác = sai_bia / số câu; tỷ lệ này ghi None với hệ thống trích xuất (span nằm trong đoạn
    truy hồi nên theo định nghĩa không bịa), chỉ báo số câu sai. Từ chối đúng tính trên câu
    ngoài phạm vi; từ chối sai tính trên câu trong phạm vi.
    """
    extractive = set(extractive_systems)
    in_scope = {g["id"]: bool(g["in_scope"]) for g in gold}
    out: dict[str, dict[str, Any]] = {}
    systems = sorted({k["system"] for k in key.values()})
    unknown = extractive - set(systems)
    if unknown:
        raise ValueError(f"--extractive: không có hệ thống {sorted(unknown)}; các hệ thống có trong khóa: {systems}")
    for system in systems:
        rows = [(k["id"], primary[c]) for c, k in key.items() if k["system"] == system and c in primary]
        counts = Counter(label for _, label in rows)
        res: dict[str, Any] = {"n": len(rows), "counts": dict(counts)}
        n_in = sum(in_scope[q] for q, _ in rows)
        n_out = len(rows) - n_in

        def ci(scores: list[float]):
            if not scores:
                return None
            r = bootstrap_ci(scores, n_resamples=n_resamples)
            return {"estimate": r.estimate, "low": r.low, "high": r.high}

        res["dung"] = ci([float(l == "dung") for q, l in rows if in_scope[q]])
        res["dung_mot_phan"] = ci([float(l == "dung_mot_phan") for q, l in rows if in_scope[q]])
        res["tu_choi_sai"] = ci([float(l == "tu_choi_sai") for q, l in rows if in_scope[q]])
        res["tu_choi_dung"] = ci([float(l == "tu_choi_dung") for q, l in rows if not in_scope[q]])
        res["n_in_scope"], res["n_out_of_scope"] = n_in, n_out
        if system in extractive:
            res["hallucination"] = None
            res["wrong_count"] = counts.get("sai_bia", 0)
        else:
            res["hallucination"] = ci([float(l == "sai_bia") for _, l in rows])
        out[system] = res
    return out
