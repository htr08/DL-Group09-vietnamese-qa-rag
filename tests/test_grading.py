"""Unit test cho src/grading.py (chấm mù ảo giác)."""
import json
from pathlib import Path

import pytest

from scripts.grading_tool import SEED, main
from src.grading import (
    agreement_by_group, apply_adjudication,
    GRADERS, SECOND_GRADER, assign_questions, build_blind_sheets, check_grade, cohen_kappa,
    list_disagreements, merge_grades, summarize,
)


def make_gold(n_in=12, n_out=3):
    rows = [{"id": f"Q{i:02d}", "question": f"Câu hỏi {i}?", "in_scope": True, "article": i + 1,
             "clause": 1, "answers": [f"đáp án {i}"]} for i in range(n_in)]
    rows += [{"id": f"Q{n_in + j:02d}", "question": f"Ngoài phạm vi {j}?", "in_scope": False,
              "article": None, "clause": None, "answers": []} for j in range(n_out)]
    return rows


def make_results(gold, systems=("sys_a", "sys_b")):
    return {s: [{"id": g["id"], "answer": f"{s} trả lời {g['id']}"} for g in gold] for s in systems}


# --- chia câu hỏi ---------------------------------------------------------


def test_assign_questions_is_balanced_and_deterministic():
    ids = [f"Q{i:02d}" for i in range(15)]
    a = assign_questions(ids, seed=1)
    assert a == assign_questions(ids, seed=1)
    counts = [list(a.values()).count(g) for g in GRADERS]
    assert counts == [5, 5, 5]
    assert a != assign_questions(ids, seed=2)


# --- bảng chấm mù ---------------------------------------------------------


def test_sheets_hide_system_names_and_cover_every_item():
    gold = make_gold()
    sheets, key = build_blind_sheets(gold, make_results(gold), seed=7)
    assert len(key) == 2 * len(gold)
    for rows in sheets.values():
        for row in rows:
            assert set(row) == {"code", "question", "gold_answers", "source", "answer", "label", "note"}
            assert row["label"] == ""
    # Mã không để lộ tên hệ thống và không theo thứ tự câu hỏi.
    assert all(c.startswith("X") and "sys" not in c for c in key)


def test_all_systems_answers_of_a_question_go_to_same_primary_grader():
    gold = make_gold()
    _, key = build_blind_sheets(gold, make_results(gold, ("s1", "s2", "s3")), seed=3)
    by_question = {}
    for k in key.values():
        by_question.setdefault(k["id"], set()).add(k["primary"])
    assert all(len(v) == 1 for v in by_question.values())


def test_recheck_goes_to_next_grader_and_fraction_is_about_30_percent():
    gold = make_gold(n_in=27, n_out=3)
    _, key = build_blind_sheets(gold, make_results(gold), seed=5)
    rechecked = [k for k in key.values() if k["second"]]
    assert all(k["second"] == SECOND_GRADER[k["primary"]] for k in rechecked)
    assert 0.25 <= len(rechecked) / len(key) <= 0.35


def test_second_grader_sheet_contains_rechecked_items_and_not_others():
    gold = make_gold()
    sheets, key = build_blind_sheets(gold, make_results(gold), seed=11)
    for grader, rows in sheets.items():
        for row in rows:
            k = key[row["code"]]
            assert grader in (k["primary"], k["second"])
    codes_in_sheets = [r["code"] for rows in sheets.values() for r in rows]
    assert len(codes_in_sheets) == len(key) + sum(1 for k in key.values() if k["second"])


def test_build_rejects_missing_answers_and_unknown_ids():
    gold = make_gold()
    results = make_results(gold)
    results["sys_a"] = results["sys_a"][:-1]
    with pytest.raises(ValueError, match="thiếu"):
        build_blind_sheets(gold, results, seed=1)
    results = make_results(gold)
    results["sys_a"][0]["id"] = "ZZZ"
    with pytest.raises(KeyError):
        build_blind_sheets(gold, results, seed=1)


# --- nhãn -----------------------------------------------------------------


def test_check_grade_enforces_scope_consistency():
    check_grade("dung", True)
    check_grade("sai_bia", False)
    check_grade("tu_choi_dung", False)
    check_grade("tu_choi_sai", True)
    for label, scope in [("tu_choi_dung", True), ("tu_choi_sai", False), ("dung", False),
                         ("dung_mot_phan", False), ("khac", True)]:
        with pytest.raises(ValueError):
            check_grade(label, scope)


# --- kappa ----------------------------------------------------------------


def test_cohen_kappa_known_values():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    # 2x2: đồng ý 20/25 -> po = 0.8; pe = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = 0.6
    a = ["x"] * 10 + ["y"] * 10 + ["x"] * 2 + ["y"] * 3
    b = ["x"] * 10 + ["y"] * 10 + ["y"] * 2 + ["x"] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.6, abs=0.05)
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


# --- gộp và tổng hợp ------------------------------------------------------


def fill_sheets(sheets, key, gold, labeller):
    in_scope = {g["id"]: g["in_scope"] for g in gold}
    for rows in sheets.values():
        for row in rows:
            k = key[row["code"]]
            row["label"] = labeller(k["system"], k["id"], in_scope[k["id"]])


def test_merge_and_summarize_end_to_end():
    gold = make_gold(n_in=12, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold), seed=9)

    def labeller(system, qid, in_scope):
        if system == "sys_a":  # luôn trả lời đúng, từ chối đúng câu ngoài phạm vi
            return "dung" if in_scope else "tu_choi_dung"
        return "sai_bia" if not in_scope or int(qid[1:]) % 2 else "dung"  # sys_b bịa nhiều

    fill_sheets(sheets, key, gold, labeller)
    primary, pairs, problems = merge_grades(sheets, key, gold)
    assert problems == [] and len(primary) == len(key)
    assert pairs and all(a == b for _, a, b in pairs)  # cùng người gán nhãn máy móc -> kappa tối đa
    s = summarize(primary, key, gold, n_resamples=200)
    assert s["sys_a"]["hallucination"]["estimate"] == 0.0
    assert s["sys_a"]["tu_choi_dung"]["estimate"] == 1.0
    assert s["sys_b"]["hallucination"]["estimate"] > 0.5
    assert s["sys_a"]["n_in_scope"] == 12 and s["sys_a"]["n_out_of_scope"] == 3


def test_merge_reports_missing_and_invalid_labels():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    rows = sheets["A"]
    rows[0]["label"] = "dung"  # có thể sai phạm vi; các dòng còn lại để trống
    _, _, problems = merge_grades(sheets, key, gold)
    assert any("chưa điền" in msg for _, msg in problems)
    assert any("thiếu nhãn của người chấm chính" in msg for _, msg in problems)


def test_extractive_system_has_no_hallucination_rate():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("gen", "ext")), seed=4)
    fill_sheets(sheets, key, gold, lambda s, q, ins: ("sai_bia" if ins else "tu_choi_dung") if s == "ext"
                else ("dung" if ins else "tu_choi_dung"))
    primary, _, problems = merge_grades(sheets, key, gold)
    assert problems == []
    s = summarize(primary, key, gold, extractive_systems=["ext"], n_resamples=100)
    assert s["ext"]["hallucination"] is None and s["ext"]["wrong_count"] == 6
    assert s["gen"]["hallucination"]["estimate"] == 0.0


# --- ẩn mục chấm lại và kiểm tra đầu vào -----------------------------------


def test_rechecked_questions_have_all_systems_so_row_counts_do_not_leak():
    gold = make_gold(n_in=27, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s1", "s2", "s3", "s4")), seed=5)
    assert any(k["second"] for k in key.values())
    for rows in sheets.values():
        per_question = {}
        for row in rows:
            qid = key[row["code"]]["id"]
            per_question[qid] = per_question.get(qid, 0) + 1
        assert set(per_question.values()) == {4}
    # Cả hệ thống của một câu hỏi cùng được chấm lại hoặc cùng không.
    by_question = {}
    for k in key.values():
        by_question.setdefault(k["id"], set()).add(k["second"])
    assert all(len(v) == 1 for v in by_question.values())


def test_build_rejects_duplicate_ids_and_missing_answer_key():
    gold = make_gold()
    results = make_results(gold)
    results["sys_a"].append(dict(results["sys_a"][0]))
    with pytest.raises(ValueError, match="nhiều lần"):
        build_blind_sheets(gold, results, seed=1)
    results = make_results(gold)
    del results["sys_a"][0]["answer"]
    with pytest.raises(ValueError, match="thiếu khóa 'answer'"):
        build_blind_sheets(gold, results, seed=1)


def test_labels_are_case_insensitive_and_duplicate_codes_are_reported():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    fill_sheets(sheets, key, gold, lambda s, q, ins: "Dung" if ins else "Tu_Choi_Dung")
    primary, _, problems = merge_grades(sheets, key, gold)
    assert problems == [] and len(primary) == len(key)
    sheets["A"].append(dict(sheets["A"][0]))
    _, _, problems = merge_grades(sheets, key, gold)
    assert any("nhiều lần" in msg for _, msg in problems)


def test_summarize_rejects_unknown_extractive_name_and_merge_rejects_wrong_split():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("gen",)), seed=4)
    fill_sheets(sheets, key, gold, lambda s, q, ins: "dung" if ins else "tu_choi_dung")
    primary, _, _ = merge_grades(sheets, key, gold)
    with pytest.raises(ValueError, match="--extractive"):
        summarize(primary, key, gold, extractive_systems=["GEN"], n_resamples=50)
    with pytest.raises(ValueError, match="--split"):
        merge_grades(sheets, key, gold[:3])


def test_merge_rejects_sheet_without_expected_columns():
    gold = make_gold(n_in=6, n_out=3)
    _, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    with pytest.raises(ValueError, match="code/label"):
        merge_grades({"A": [{"code;question;label": "X0001;a;dung"}]}, key, gold)


def test_merge_rejects_key_that_does_not_cover_gold_split():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    extra = gold + [{"id": "Q99", "question": "?", "in_scope": True, "article": 1, "clause": 1, "answers": ["x"]}]
    with pytest.raises(ValueError, match="--split"):
        merge_grades(sheets, key, extra)


def test_merge_rejects_key_where_one_system_misses_a_question():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s1", "s2")), seed=2)
    dropped = next(c for c, k in key.items() if k["system"] == "s2")
    partial = {c: k for c, k in key.items() if c != dropped}  # s1 vẫn đủ nên hợp id vẫn khớp gold
    with pytest.raises(ValueError, match="s2: thừa 0, thiếu 1"):
        merge_grades(sheets, partial, gold)


def test_merge_rejects_duplicate_system_question_pair():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    key["X9999"] = dict(next(iter(key.values())))
    with pytest.raises(ValueError, match="trùng"):
        merge_grades(sheets, key, gold)


def test_gold_duplicate_ids_are_rejected():
    gold = make_gold(n_in=6, n_out=3)
    dup = gold + [dict(gold[0])]
    with pytest.raises(ValueError, match="trùng"):
        build_blind_sheets(dup, make_results(gold, ("s",)), seed=2)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    with pytest.raises(ValueError, match="trùng"):
        merge_grades(sheets, key, dup)


def test_merge_reports_row_outside_graders_assignment():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    fill_sheets(sheets, key, gold, lambda s, q, ins: "dung" if ins else "tu_choi_dung")
    foreign = next(c for c, k in key.items() if "A" not in (k["primary"], k["second"]))
    sheets["A"].append({"code": foreign, "label": "dung", "note": ""})
    _, _, problems = merge_grades(sheets, key, gold)
    assert any(c == foreign and "không thuộc phần" in m for c, m in problems)


def test_list_disagreements_reports_code_system_and_labels():
    gold = make_gold(n_in=12, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s1", "s2")), seed=9)
    fill_sheets(sheets, key, gold, lambda s, q, ins: "dung" if ins else "tu_choi_dung")
    _, pairs, _ = merge_grades(sheets, key, gold)
    assert pairs and list_disagreements(pairs, key) == []

    in_scope = {g["id"]: g["in_scope"] for g in gold}
    code = next(c for c, k in key.items() if k["second"] and in_scope[k["id"]])
    for row in sheets[key[code]["second"]]:
        if row["code"] == code:
            row["label"] = "sai_bia"
    _, pairs, problems = merge_grades(sheets, key, gold)
    assert problems == []
    assert list_disagreements(pairs, key) == [
        {"code": code, "system": key[code]["system"], "id": key[code]["id"], "primary": "dung", "second": "sai_bia"}
    ]


def _write_cli_inputs(tmp_path):
    gold = make_gold(n_in=12, n_out=3)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    for split in ("dev", "test"):
        (gold_dir / f"gold_{split}.jsonl").write_text(
            "\n".join(json.dumps(g, ensure_ascii=False) for g in gold) + "\n", encoding="utf-8")
    answers = tmp_path / "s.jsonl"
    answers.write_text("\n".join(json.dumps({"id": g["id"], "answer": "a"}) for g in gold) + "\n", encoding="utf-8")
    return gold_dir, answers


def test_export_requires_private_seed_for_test_split_but_not_dev(tmp_path):
    gold_dir, answers = _write_cli_inputs(tmp_path)

    def run(split, *extra):
        return main(["export", "--split", split, "--system", f"s={answers}", "--gold-dir", str(gold_dir),
                     "--out-dir", str(tmp_path / f"out_{split}_{len(extra)}"), *extra])

    assert run("test") == 1
    assert run("all") == 1
    assert run("test", "--seed", str(SEED)) == 1
    assert run("test", "--seed", "5") == 0
    assert run("dev") == 0


def test_merge_flags_sheet_rows_edited_after_export():
    gold = make_gold(n_in=6, n_out=3)
    sheets, key = build_blind_sheets(gold, make_results(gold, ("s",)), seed=2)
    fill_sheets(sheets, key, gold, lambda s, q, ins: "dung" if ins else "tu_choi_dung")
    # Khoảng trắng đầu/cuối và xuống dòng CRLF (do bảng tính lưu lại) không bị coi là sửa nội dung.
    sheets["A"][0]["answer"] = " " + sheets["A"][0]["answer"].replace("\n", "\r\n") + " "
    _, _, problems = merge_grades(sheets, key, gold)
    assert problems == []

    edited = sheets["B"][0]["code"]
    for field in ("question", "gold_answers", "source", "answer"):
        sheets["B"][0][field] += " đã sửa"
        _, _, problems = merge_grades(sheets, key, gold)
        assert any(code == edited and "khác lúc xuất" in msg for code, msg in problems), field
        sheets["B"][0][field] = sheets["B"][0][field][: -len(" đã sửa")]


def test_agreement_by_group_separates_generative_and_extractive():
    key = {
        "X1": {"system": "gen", "id": "Q1"}, "X2": {"system": "gen", "id": "Q2"},
        "X3": {"system": "ext", "id": "Q1"}, "X4": {"system": "ext", "id": "Q2"},
    }
    pairs = [("X1", "dung", "dung"), ("X2", "sai_bia", "dung"), ("X3", "sai_bia", "sai_bia"), ("X4", "dung", "dung")]
    out = agreement_by_group(pairs, key, extractive_systems=["ext"])
    assert out["all"]["n_pairs"] == 4
    assert out["generative"]["n_pairs"] == 2 and out["extractive"]["n_pairs"] == 2
    assert "kappa_hallucination" in out["generative"] and "kappa_hallucination" not in out["extractive"]
    assert out["extractive"]["kappa_5_labels"] == 1.0


def test_export_rejects_empty_or_error_answers_unless_allowed(tmp_path):
    gold_dir, answers = _write_cli_inputs(tmp_path)
    rows = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()]
    rows[0]["answer"] = ""
    rows[1]["answer"] = None
    rows[2]["error"] = "TimeoutError()"
    answers.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def run(*extra):
        return main(["export", "--split", "dev", "--system", f"s={answers}", "--gold-dir", str(gold_dir),
                     "--out-dir", str(tmp_path / f"out{len(extra)}"), *extra])

    assert run() == 1
    assert not (tmp_path / "out0" / "key.json").exists()
    assert run("--allow-empty") == 0


def test_export_rejects_unknown_ids_but_filters_other_split(tmp_path, capsys):
    gold = make_gold(n_in=12, n_out=3)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    for split, rows in (("dev", gold[:5]), ("test", gold[5:])):
        (gold_dir / f"gold_{split}.jsonl").write_text(
            "\n".join(json.dumps(g, ensure_ascii=False) for g in rows) + "\n", encoding="utf-8")
    answers = tmp_path / "s.jsonl"

    def run(ids, out):
        answers.write_text("".join(json.dumps({"id": i, "answer": "a"}) + "\n" for i in ids), encoding="utf-8")
        return main(["export", "--split", "test", "--seed", "5", "--system", f"s={answers}",
                     "--gold-dir", str(gold_dir), "--out-dir", str(tmp_path / out)])

    all_ids = [g["id"] for g in gold]
    assert run(all_ids, "ok") == 0  # file chạy cả hai split: phần dev được lọc, có thông báo
    assert "bỏ 5 dòng" in capsys.readouterr().err
    assert run(all_ids + ["LA01"], "bad") == 1
    assert "LA01" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()



# --- hiệu chỉnh nhãn sau khi mở khóa ---------------------------------------


def _adjudication_case():
    gold = make_gold()
    sheets, key = build_blind_sheets(gold, make_results(gold), seed=5)
    fill_sheets(sheets, key, gold, lambda system, qid, in_scope: "dung" if in_scope else "tu_choi_dung")
    primary, _, problems = merge_grades(sheets, key, gold)
    assert not problems
    code = next(c for c, k in key.items() if k["id"] == "Q00")
    row = {"code": code, "id": "Q00", "system": key[code]["system"], "label_blind": "dung",
           "label_adjusted": "sai_bia", "reason": "trái giao thức"}
    return gold, key, primary, row


def test_adjudication_changes_only_listed_items_and_keeps_blind_labels():
    gold, key, primary, row = _adjudication_case()
    before = dict(primary)
    labels = apply_adjudication(primary, [row], key, gold)
    assert primary == before
    assert {c for c in labels if labels[c] != primary[c]} == {row["code"]}
    assert labels[row["code"]] == "sai_bia"


@pytest.mark.parametrize("change", [
    {"code": "X9999"}, {"id": "Q01"}, {"system": "khac"}, {"label_blind": "dung_mot_phan"},
    {"label_adjusted": "dung"}, {"label_adjusted": "tu_choi_dung"}, {"reason": ""},
])
def test_adjudication_rejects_inconsistent_rows(change):
    gold, key, primary, row = _adjudication_case()
    with pytest.raises(ValueError):
        apply_adjudication(primary, [{**row, **change}], key, gold)


def test_adjudication_rejects_duplicate_code():
    gold, key, primary, row = _adjudication_case()
    with pytest.raises(ValueError, match="lặp lại"):
        apply_adjudication(primary, [row, row], key, gold)


@pytest.mark.parametrize("name, extra", [
    ("grading_test.json", []),
    ("grading_test_adjudicated.json", ["--adjudication", "grading/adjudication.csv"]),
])
def test_committed_week5_summaries_match_sheets(tmp_path, name, extra):
    results = Path(__file__).resolve().parents[1] / "docs" / "results" / "test_week5"
    extra = [str(results / a) if a.endswith(".csv") else a for a in extra]
    out = tmp_path / name
    assert main(["summarize", "--split", "test", "--dir", str(results / "grading"), "--extractive", "b1",
                 "--extractive", "extractive", "--json", str(out), *extra]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads((results / name).read_text(encoding="utf-8"))
