import json
import types

import pytest

import scripts.run_b2 as run_b2


def test_ingest_ok_requires_full_success():
    assert run_b2._ingest_ok(types.SimpleNamespace(status="success", chunks_count=10))
    # ingest lỗi nhưng đã tạo một phần chunk: không được chạy tiếp
    assert not run_b2._ingest_ok(types.SimpleNamespace(status="failed", chunks_count=7))
    assert not run_b2._ingest_ok(types.SimpleNamespace(status="failed", chunks_count=0))


def test_budget_is_shared_across_callers_and_stops_at_cap(tmp_path):
    budget = tmp_path / "budget.json"
    assert run_b2._spend_generate_budget(budget, 2, "m") == 1
    assert run_b2._spend_generate_budget(budget, 2, "m") == 2
    with pytest.raises(run_b2.QuotaStop):
        run_b2._spend_generate_budget(budget, 2, "m")
    assert not budget.with_suffix(".lock").exists()


def test_budget_is_per_model(tmp_path):
    budget = tmp_path / "budget.json"
    run_b2._spend_generate_budget(budget, 1, "a")
    assert run_b2._spend_generate_budget(budget, 1, "b") == 1
    with pytest.raises(run_b2.QuotaStop):
        run_b2._spend_generate_budget(budget, 1, "a")


def test_budget_resets_on_new_quota_day(tmp_path, monkeypatch):
    budget = tmp_path / "budget.json"
    monkeypatch.setattr(run_b2, "_quota_day", lambda: "2026-12-01")
    run_b2._spend_generate_budget(budget, 1, "m")
    monkeypatch.setattr(run_b2, "_quota_day", lambda: "2026-12-02")
    assert run_b2._spend_generate_budget(budget, 1, "m") == 1


def test_file_lock_blocks_second_holder(tmp_path):
    lock = tmp_path / "x.lock"
    with run_b2._file_lock(lock):
        with pytest.raises(TimeoutError):
            with run_b2._file_lock(lock, timeout=0.2):
                pass
    assert not lock.exists()


def _manifest(**kw):
    base = {"chat_model": "gemini-2.5-flash", "pdf_sha256": "p", "gold_sha256": "g",
            "argv": ["--gen-budget", "18"], "gen_budget": 18, "created_at": "t1"}
    base.update(kw)
    return base


def test_manifest_written_on_first_run_and_accepts_identical_resume(tmp_path):
    path = tmp_path / "out.manifest.json"
    run_b2._check_manifest(path, _manifest(), has_results=False)
    assert json.loads(path.read_text(encoding="utf-8"))["chat_model"] == "gemini-2.5-flash"
    # chỉ khác các khóa chỉ để ghi chép (dòng lệnh, ngân sách, thời điểm): vẫn hợp lệ
    run_b2._check_manifest(path, _manifest(argv=["--limit", "5"], gen_budget=22, created_at="t2"), has_results=True)


def test_manifest_rejects_resume_with_other_model(tmp_path):
    path = tmp_path / "out.manifest.json"
    run_b2._check_manifest(path, _manifest(), has_results=False)
    with pytest.raises(run_b2.ManifestMismatch, match="chat_model"):
        run_b2._check_manifest(path, _manifest(chat_model="gemini-3.8-flash"), has_results=True)


def test_manifest_rejects_changed_input_hash(tmp_path):
    path = tmp_path / "out.manifest.json"
    run_b2._check_manifest(path, _manifest(), has_results=False)
    with pytest.raises(run_b2.ManifestMismatch, match="gold_sha256"):
        run_b2._check_manifest(path, _manifest(gold_sha256="other"), has_results=True)


def test_manifest_missing_with_existing_results(tmp_path):
    path = tmp_path / "out.manifest.json"
    with pytest.raises(run_b2.ManifestMismatch):
        run_b2._check_manifest(path, _manifest(), has_results=True)
    run_b2._check_manifest(path, _manifest(), has_results=True, allow_missing=True)
    assert path.exists()
