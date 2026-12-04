import json
import sys
import types

import pytest

import scripts.run_b2 as run_b2


def test_ingest_ok_requires_full_success():
    assert run_b2._ingest_ok(types.SimpleNamespace(status="success", chunks_count=10))
    # ingest lỗi nhưng đã tạo một phần chunk: không được chạy tiếp
    assert not run_b2._ingest_ok(types.SimpleNamespace(status="failed", chunks_count=7))
    assert not run_b2._ingest_ok(types.SimpleNamespace(status="failed", chunks_count=0))


def _run_with_fake_engine(tmp_path, monkeypatch, old_results: str):
    """Chạy _run với mã gốc và Qdrant giả; trả về (mã thoát, số lần nạp tài liệu, tệp kết quả)."""
    ingested = []
    settings = types.SimpleNamespace(
        GEMINI_CHAT_MODEL="m", GEMINI_EMBEDDING_MODEL="e", RRF_K=15, DEFAULT_TOP_K=5, CHUNK_SIZE=300,
        CHUNK_OVERLAP=50, GEMINI_TEMPERATURE=0.2, GEMINI_MAX_OUTPUT_TOKENS=8192)

    def process_document(**kw):
        ingested.append(kw)
        return types.SimpleNamespace(status="failed", chunks_count=0, message="giả")

    engine = types.SimpleNamespace(
        settings=settings, generator=types.SimpleNamespace(prompt="p", llm=None),
        processor=types.SimpleNamespace(process_document=process_document))
    for name, attrs in {"qdrant_client": {"QdrantClient": lambda *a: None}, "legacy": {}, "legacy.rag": {},
                        "legacy.rag.pipeline": {"MarketingRAGEngine": lambda **kw: engine}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(run_b2, "_install_settings_stub", lambda key: None)
    monkeypatch.setattr(run_b2, "_throttle_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(run_b2, "_make_llm", lambda *a, **kw: None)
    for split, qid in (("dev", "A01"), ("test", "A02")):
        (tmp_path / f"gold_{split}.jsonl").write_text(
            json.dumps({"id": qid, "question": "q"}) + "\n", encoding="utf-8")
    (tmp_path / "doc.pdf").write_bytes(b"pdf")
    out = tmp_path / "out.jsonl"
    out.write_text(old_results, encoding="utf-8")
    args = types.SimpleNamespace(
        base_dir=str(tmp_path), pdf=str(tmp_path / "doc.pdf"), gold_dir=str(tmp_path), limit=0,
        embed_cache=str(tmp_path / "emb.pkl"), budget_file=str(tmp_path / "budget.json"), timeout=1,
        gen_budget=1, embed_budget=950, allow_no_manifest=True, allow_legacy_embed_cache=False)
    return run_b2._run(args, "key", out), len(ingested), out


def test_invalid_old_results_stop_before_ingestion(tmp_path, monkeypatch):
    code, n_ingest, out = _run_with_fake_engine(tmp_path, monkeypatch, "{hỏng\n")
    assert (code, n_ingest) == (7, 0)
    assert out.read_text(encoding="utf-8") == "{hỏng\n"


def test_failed_ingestion_leaves_old_results_untouched(tmp_path, monkeypatch):
    old = json.dumps({"id": "A01", "error": "Timeout"}) + "\n"
    code, n_ingest, out = _run_with_fake_engine(tmp_path, monkeypatch, old)
    assert (code, n_ingest) == (2, 1)
    assert out.read_text(encoding="utf-8") == old


def test_budget_is_shared_across_callers_and_stops_at_cap(tmp_path):
    budget = tmp_path / "budget.json"
    assert run_b2._spend_budget(budget, 2, "m") == 1
    assert run_b2._spend_budget(budget, 2, "m") == 2
    with pytest.raises(run_b2.QuotaStop):
        run_b2._spend_budget(budget, 2, "m")
    assert not budget.with_suffix(".lock").exists()


def test_budget_is_per_model(tmp_path):
    budget = tmp_path / "budget.json"
    run_b2._spend_budget(budget, 1, "a")
    assert run_b2._spend_budget(budget, 1, "b") == 1
    with pytest.raises(run_b2.QuotaStop):
        run_b2._spend_budget(budget, 1, "a")


def test_budget_resets_on_new_quota_day(tmp_path, monkeypatch):
    budget = tmp_path / "budget.json"
    monkeypatch.setattr(run_b2, "_quota_day", lambda: "2026-12-01")
    run_b2._spend_budget(budget, 1, "m")
    monkeypatch.setattr(run_b2, "_quota_day", lambda: "2026-12-02")
    assert run_b2._spend_budget(budget, 1, "m") == 1


@pytest.mark.parametrize("utc, day", [
    ("2026-01-15T07:59", "2026-01-14"), ("2026-01-15T08:00", "2026-01-15"),  # UTC-8
    ("2026-07-15T06:59", "2026-07-14"), ("2026-07-15T07:00", "2026-07-15"),  # UTC-7
    ("2026-03-08T07:30", "2026-03-07"), ("2026-03-09T07:30", "2026-03-09"),  # trước/sau khi đổi sang giờ mùa hè
    ("2026-11-01T07:30", "2026-11-01"), ("2026-11-02T07:30", "2026-11-01"),  # trước/sau khi về giờ chuẩn
])
def test_quota_day_follows_pacific_dst(utc, day):
    now = run_b2.dt.datetime.fromisoformat(utc).replace(tzinfo=run_b2.dt.timezone.utc)
    assert run_b2._quota_day(now) == day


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


def test_embed_cache_roundtrip_and_model_mismatch(tmp_path):
    path = tmp_path / "emb.pkl"
    assert run_b2._load_embed_cache(path, "model-a") == {}  # chưa có đệm
    run_b2._save_embed_cache(path, "model-a", {"x": [1.0, 2.0]})
    assert run_b2._load_embed_cache(path, "model-a") == {"x": [1.0, 2.0]}
    # đổi model embedding mà dùng lại đệm cũ: phải dừng
    with pytest.raises(run_b2.CacheMismatch, match="model-a"):
        run_b2._load_embed_cache(path, "model-b")


def test_legacy_embed_cache_requires_explicit_opt_in(tmp_path):
    import pickle

    path = tmp_path / "old.pkl"
    pickle.dump({"x": [1.0]}, open(path, "wb"))  # định dạng cũ: không ghi model
    with pytest.raises(run_b2.CacheMismatch):
        run_b2._load_embed_cache(path, "model-a")
    assert run_b2._load_embed_cache(path, "model-a", allow_legacy=True) == {"x": [1.0]}


def test_embed_rate_limit_is_shared_through_the_file(tmp_path):
    rate = tmp_path / "rate.json"
    # hai "tiến trình" cùng dùng một tệp: tổng lượt không được vượt giới hạn
    assert run_b2._acquire_embed_slots(rate, 60, 80, now=1000.0) == 0.0
    assert run_b2._acquire_embed_slots(rate, 20, 80, now=1001.0) == 0.0
    delay = run_b2._acquire_embed_slots(rate, 1, 80, now=1002.0)
    assert delay > 0
    # sau khi các mốc đầu hết hạn (60 giây) thì lấy được
    assert run_b2._acquire_embed_slots(rate, 1, 80, now=1000.0 + 61) == 0.0
    assert not rate.with_suffix(".lock").exists()


def test_embed_rate_delay_matches_oldest_expiry(tmp_path):
    rate = tmp_path / "rate.json"
    run_b2._acquire_embed_slots(rate, 80, 80, now=1000.0)
    delay = run_b2._acquire_embed_slots(rate, 1, 80, now=1010.0)
    assert 50 <= delay <= 51.5  # mốc cũ nhất hết hạn sau ~50 giây (+0,5 giây dự phòng)


def test_library_versions_reports_missing_as_none(monkeypatch):
    monkeypatch.setattr(run_b2, "_LIBRARIES", ("pytest", "thu-vien-khong-ton-tai-xyz"))
    v = run_b2._library_versions()
    assert v["pytest"] and v["thu-vien-khong-ton-tai-xyz"] is None


def test_manifest_rejects_library_version_change(tmp_path):
    path = tmp_path / "out.manifest.json"
    run_b2._check_manifest(path, _manifest(libraries={"langchain-google-genai": "1.0"}), has_results=False)
    with pytest.raises(run_b2.ManifestMismatch, match="libraries"):
        run_b2._check_manifest(path, _manifest(libraries={"langchain-google-genai": "2.0"}), has_results=True)


CFG = {"chat_model": "m", "top_k": 5}
QS = [{"id": "A01", "question": "q1"}, {"id": "A02", "question": "q2"}]


def _row(qid="A01", **kw):
    r = {"id": qid, "question": {"A01": "q1", "A02": "q2"}.get(qid, "x"), "answer": "a", "config": CFG, "error": None}
    r.update(kw)
    return json.dumps(r)


def _write(tmp_path, *lines):
    p = tmp_path / "out.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_resume_keeps_valid_rows_and_drops_error_rows(tmp_path):
    p = _write(tmp_path, _row("A01"), _row("A02", answer=None, error="Timeout"))
    kept = run_b2._load_resume_rows(p, QS, CFG)
    assert [json.loads(k)["id"] for k in kept] == ["A01"]


@pytest.mark.parametrize("bad, expect", [
    (lambda: [_row("A01"), _row("A01")], "trùng"),
    (lambda: [_row("A01", answer="  ")], "rỗng"),
    (lambda: [_row("A01", question="khác")], "câu hỏi khác"),
    (lambda: [_row("A01", config={"chat_model": "other", "top_k": 5})], "config khác"),
    (lambda: [_row("A99")], "không có trong gold"),
    (lambda: [_row("A01"), "{hỏng"], "JSON hỏng"),
])
def test_resume_rejects_inconsistent_results(tmp_path, bad, expect):
    p = _write(tmp_path, *bad())
    with pytest.raises(run_b2.ResumeInvalid, match=expect):
        run_b2._load_resume_rows(p, QS, CFG)


def test_base_digest_ignores_line_endings_and_pycache_but_not_content(tmp_path):
    legacy = tmp_path / "legacy"
    (legacy / "rag").mkdir(parents=True)
    (legacy / "rag" / "a.py").write_bytes(b"x = 1\n")
    ref = run_b2._base_digest(tmp_path)
    (legacy / "rag" / "a.py").write_bytes(b"x = 1\r\n")
    (legacy / "__pycache__").mkdir()
    (legacy / "__pycache__" / "a.pyc").write_bytes(b"0")
    assert run_b2._base_digest(tmp_path) == ref
    (legacy / "rag" / "a.py").write_bytes(b"x = 2\n")
    assert run_b2._base_digest(tmp_path) != ref
    (legacy / "rag" / "a.py").write_bytes(b"x = 1\n")
    (legacy / "extra.py").write_bytes(b"")
    assert run_b2._base_digest(tmp_path) != ref


def test_main_stops_when_base_code_differs(tmp_path, monkeypatch):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(sys, "argv", ["run_b2.py", "--base-dir", str(tmp_path), "--pdf", "p", "--gold-dir", "g",
                                      "--out", str(out), "--embed-cache", str(tmp_path / "e.pkl")])
    assert run_b2.main() == 9
    assert not out.with_suffix(".lock").exists()


def test_embedding_day_budget_counts_batches(tmp_path):
    budget = tmp_path / "embed_day.json"
    assert run_b2._spend_budget(budget, 100, "e", 60, "embedding") == 60
    with pytest.raises(run_b2.QuotaStop, match="embedding"):
        run_b2._spend_budget(budget, 100, "e", 41, "embedding")
    assert run_b2._spend_budget(budget, 100, "e", 40, "embedding") == 100


def test_watchdog_removes_result_lock_before_exit(tmp_path):
    import os

    lock = tmp_path / "out.lock"
    release = run_b2._lock_releaser(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY), lock)
    codes = []
    run_b2._watchdog_kill("A01", 1.0, release, exit_fn=lambda code: codes.append((code, lock.exists())))
    assert codes == [(4, False)]
    release()  # khối finally của main gọi lại: không lỗi



def test_resume_rejects_wrong_split(tmp_path):
    qs = [{"id": "A01", "question": "q1", "split": "dev"}]
    assert run_b2._load_resume_rows(_write(tmp_path, _row("A01", split="dev")), qs, CFG)
    with pytest.raises(run_b2.ResumeInvalid, match="split"):
        run_b2._load_resume_rows(_write(tmp_path, _row("A01", split="test")), qs, CFG)


def test_embed_query_retries_are_each_counted(tmp_path, monkeypatch):
    calls = []

    class Client:
        def embed_query(self, text):
            calls.append(text)
            if len(calls) < 3:
                raise RuntimeError("503")
            return [1.0]

    class Service:  # cùng vòng thử lại với GeminiEmbeddingService.embed_query của mã gốc
        client = Client()

        def embed_documents(self, texts):
            return []

        def embed_query(self, text):
            for attempt in range(3):
                try:
                    return self.client.embed_query(text)
                except RuntimeError:
                    if attempt == 2:
                        raise

    gemini = types.SimpleNamespace(GeminiEmbeddingService=Service)
    for name in ("legacy", "legacy.rag"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    package = types.ModuleType("legacy.rag.embeddings")
    package.gemini = gemini
    monkeypatch.setitem(sys.modules, "legacy.rag.embeddings", package)
    run_b2._throttle_embeddings(tmp_path / "emb.pkl", lambda: "e", tmp_path / "rate.json")
    service = Service()
    assert service.embed_query("q") == [1.0]
    assert service.embed_query("q") == [1.0]  # không bọc client hai lần
    used = json.loads((tmp_path / "run_b2_embed_day.json").read_text(encoding="utf-8"))["used"]["e"]
    assert used == len(calls) == 4


def test_embed_cache_save_merges_with_other_writer_and_leaves_no_temp(tmp_path):
    path = tmp_path / "emb.pkl"
    run_b2._save_embed_cache(path, "m", {"a": [1.0]})
    run_b2._save_embed_cache(path, "m", {"b": [2.0]})  # tiến trình thứ hai không biết khóa "a"
    assert run_b2._load_embed_cache(path, "m") == {"a": [1.0], "b": [2.0]}
    assert [f.name for f in tmp_path.iterdir()] == ["emb.pkl"]
    with pytest.raises(run_b2.CacheMismatch):
        run_b2._save_embed_cache(path, "other", {"c": [3.0]})


def test_embed_cache_survives_interrupted_write(tmp_path, monkeypatch):
    path = tmp_path / "emb.pkl"
    run_b2._save_embed_cache(path, "m", {"a": [1.0]})

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_b2.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_b2._save_embed_cache(path, "m", {"b": [2.0]})
    assert run_b2._load_embed_cache(path, "m") == {"a": [1.0]}
