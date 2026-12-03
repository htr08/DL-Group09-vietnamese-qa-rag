import csv
import importlib.util
import json
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "samsung_compare", ROOT / "docs" / "results" / "samsung_label_check" / "compare.py")
cmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp)

CMAP = {"C1": "chunk_a", "C2": "chunk_b"}


def gold(**kw):
    g = {"id": "S01", "question": "Máy phát hành năm nào?", "relevant_ids": ["chunk_a"], "answer": "2024",
         "in_scope": True}
    g.update(kw)
    return {g["id"]: g}


def row(**kw):
    r = {"id": "S01", "q": "Máy phát hành năm nào?", "ok": "có", "chunk": "C1", "ans": "2024", "clear": "có",
         "note": ""}
    r.update(kw)
    return [r["id"], r["q"], r["ok"], r["chunk"], r["ans"], r["clear"], r["note"]]


def test_check_ids_reports_missing_duplicate_and_extra():
    g = {**gold(), **gold(id="S02")}
    assert cmp.check_ids([row(), row(id="S02")], g) == []
    assert any("thiếu" in e and "S02" in e for e in cmp.check_ids([row()], g))
    assert any("trùng" in e and "S01" in e for e in cmp.check_ids([row(), row(), row(id="S02")], g))
    assert any("không có trong gold" in e for e in cmp.check_ids([row(), row(id="S02"), row(id="S99")], g))


def test_row_with_content_but_empty_id_is_an_error():
    errors = cmp.check_ids([row(), row(id="  ")], gold())
    assert len(errors) == 1 and "id rỗng" in errors[0] and "[3]" in errors[0]


def test_fully_blank_rows_are_ignored():
    assert cmp.check_ids([row(), [""] * 7, []], gold()) == []


def _run_main(tmp_path, monkeypatch, rows):
    """Chạy main() với phiếu tạm; gold lấy từ lệnh git giả, không cần origin/main."""
    sheet, report = tmp_path / "phieu.csv", tmp_path / "bao_cao.md"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["id"] * 7, *rows])

    def fake_git(args, **kw):
        out = "abc1234\n" if args[1] == "rev-parse" else json.dumps(gold()["S01"]).encode("utf-8")
        return types.SimpleNamespace(stdout=out)

    monkeypatch.setattr(cmp.subprocess, "run", fake_git)
    monkeypatch.setattr(cmp.json, "load", lambda f: CMAP)
    monkeypatch.setattr(cmp.sys, "argv", ["compare.py", str(sheet), str(report)])
    return cmp.main(), report


def test_main_writes_no_report_when_a_row_has_no_id(tmp_path, monkeypatch):
    code, report = _run_main(tmp_path, monkeypatch, [row(), row(id="")])
    assert code == 2 and not report.exists()


def test_main_ignores_trailing_blank_rows_in_the_count(tmp_path, monkeypatch):
    code, report = _run_main(tmp_path, monkeypatch, [row(), [""] * 7])
    assert code == 0 and "| Số câu trong phiếu | 1 |" in report.read_text(encoding="utf-8")


def test_clean_row_has_no_flags():
    stats, detail, problems = cmp.analyze([row()], gold(), CMAP)
    assert stats["cau_co_van_de"] == 0 and stats["chunk_trung"] == 1 and not problems


def test_question_text_must_match_gold():
    stats, detail, _ = cmp.analyze([row(q="Câu hỏi khác hẳn")], gold(), CMAP)
    assert stats["cau_hoi_lech"] == 1 and stats["cau_co_van_de"] == 1


def test_empty_clarity_column_is_flagged():
    stats, detail, _ = cmp.analyze([row(clear="")], gold(), CMAP)
    assert any("cau_hoi_ro_nghia" in f for f in detail[0][2])


def test_empty_answer_and_chunk_are_flagged():
    stats, detail, _ = cmp.analyze([row(ans="", chunk="")], gold(), CMAP)
    flags = " ".join(detail[0][2])
    assert "CHƯA ĐIỀN chunk" in flags and "chưa điền đáp án" in flags


def test_chunk_comparison_classes():
    assert cmp.analyze([row(chunk="C1;C2")], gold(), CMAP)[0]["b_thieu_chunk"] == 1
    assert cmp.analyze([row(chunk="C2")], gold(), CMAP)[0]["chunk_khac"] == 1
    g = gold(relevant_ids=["chunk_a", "chunk_b"])
    assert cmp.analyze([row(chunk="C1")], g, CMAP)[0]["b_thua_chunk"] == 1


def test_formal_only_is_only_a_hint_for_parenthetical_difference():
    assert cmp.formal_only("No", "No (Card slot No)")
    assert not cmp.formal_only("No", "No, nhưng có eSIM")
    assert not cmp.formal_only("2024", "2023")


def test_any_different_answer_is_flagged_regardless_of_f1():
    # F1 = 0,67 và 0,5: trước đây dưới ngưỡng 0,5 mới được kiểm nên bị bỏ qua.
    for ans, ref in (("240fps", "240fps @FHD"), ("No", "No (eSIM supported)"), ("AKG", "Tuned by AKG")):
        stats, detail, _ = cmp.analyze([row(ans=ans)], gold(answer=ref), CMAP)
        assert stats["answer_khac"] == 1 and stats["cau_co_van_de"] == 1, (ans, ref)


def test_parenthetical_difference_is_flagged_with_hint_not_exempted():
    stats, detail, _ = cmp.analyze([row(ans="No")], gold(answer="No (eSIM supported)"), CMAP)
    assert stats["cau_co_van_de"] == 1 and "trong ngoặc" in " ".join(detail[0][2])


def test_identical_after_normalization_is_not_flagged():
    stats, _, _ = cmp.analyze([row(ans="  Phát   hành 2024 ")], gold(answer="phát hành 2024"), CMAP)
    assert stats["answer_khac"] == 0 and stats["cau_co_van_de"] == 0


def test_scope_mismatch_is_counted():
    stats, _, _ = cmp.analyze([row(ok="không")], gold(), CMAP)
    assert stats["in_scope_lech"] == 1
