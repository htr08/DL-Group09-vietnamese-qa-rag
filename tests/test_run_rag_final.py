"""Unit test cho scripts/run_rag_final.py: các chốt chặn và định dạng đầu ra, không cần GPU."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_rag_final", ROOT / "scripts" / "run_rag_final.py")
rrf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rrf)


def cfg(frozen=False):
    return {"frozen": frozen, "retrieval": {"top_k": 3, "rrf_k": 60, "title_rerank": False},
            "generation": {"prompt": "constrained", "max_new_tokens": 256, "max_retries": 2, "seed": 0},
            "extractive": {"null_threshold": 0.0}}


def test_repo_config_is_valid_and_frozen_with_chosen_values():
    loaded = rrf.load_config(rrf.DEFAULT_CONFIG)
    assert loaded["frozen"] is True
    assert loaded["retrieval"] == {"top_k": 3, "rrf_k": 60, "title_rerank": False}
    assert loaded["generation"]["prompt"] == "constrained" and loaded["extractive"]["null_threshold"] == 0.0


def test_load_config_rejects_missing_keys_and_wrong_prompt(tmp_path):
    bad = cfg()
    del bad["retrieval"]["top_k"]
    (tmp_path / "a.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="top_k"):
        rrf.load_config(tmp_path / "a.json")
    bad = cfg()
    bad["generation"]["prompt"] = "unconstrained"
    (tmp_path / "b.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="constrained"):
        rrf.load_config(tmp_path / "b.json")


def test_test_split_requires_frozen_confirmation_and_empty_out_dir(tmp_path):
    with pytest.raises(RuntimeError, match="frozen"):
        rrf.check_run_allowed("test", cfg(False), tmp_path, True, False)
    with pytest.raises(RuntimeError, match="confirm"):
        rrf.check_run_allowed("test", cfg(True), tmp_path, False, False)
    rrf.check_run_allowed("test", cfg(True), tmp_path, True, False)
    rrf.output_paths(tmp_path, "test")["generation"].write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="không chạy lại"):
        rrf.check_run_allowed("test", cfg(True), tmp_path, True, True)  # --overwrite không áp dụng cho test


def test_dev_split_runs_unfrozen_but_not_over_existing_output(tmp_path):
    rrf.check_run_allowed("dev", cfg(False), tmp_path, False, False)
    rrf.output_paths(tmp_path, "dev")["results"].write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="overwrite"):
        rrf.check_run_allowed("dev", cfg(False), tmp_path, False, False)
    rrf.check_run_allowed("dev", cfg(False), tmp_path, False, True)


def test_load_items_checks_split_against_gold_split(tmp_path):
    def write(name, rows):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    write("gold_dev.jsonl", [{"id": "B", "split": "dev", "in_scope": True, "question": "q"},
                             {"id": "A", "split": "dev", "in_scope": False, "question": "q"}])
    write("gold_test.jsonl", [{"id": "T", "split": "test", "in_scope": True, "question": "q"}])
    (tmp_path / "s.json").write_text(json.dumps({"dev_ids": ["A", "B"]}), encoding="utf-8")
    assert [i["id"] for i in rrf.load_items("dev", tmp_path, tmp_path / "s.json")] == ["A", "B"]
    assert [i["id"] for i in rrf.load_items("test", tmp_path, tmp_path / "s.json")] == ["T"]
    (tmp_path / "s.json").write_text(json.dumps({"dev_ids": ["A", "T"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        rrf.load_items("dev", tmp_path, tmp_path / "s.json")
    with pytest.raises(ValueError, match="dev_ids"):
        rrf.load_items("test", tmp_path, tmp_path / "s.json")


def test_modes_cover_table3_systems_run_by_this_script():
    assert rrf.MODES == ("generation", "basic", "extractive", "b1")
    assert rrf.BASIC_PROMPT == "unconstrained"


def test_real_gold_splits_pass_checks():
    assert len(rrf.load_items("dev")) == 30
    test_items = rrf.load_items("test")
    assert len(test_items) == 70 and sum(not i["in_scope"] for i in test_items) == 7


def test_run_and_write_outputs_feed_grading_tool(tmp_path):
    items = [{"id": "A1", "question": "q1", "in_scope": True}, {"id": "A2", "question": "q2", "in_scope": False}]
    fns = {"generation": lambda q: {"answer": f"g {q}", "sources": ["x"], "seconds": 1.0, "retrieval_seconds": 0.5},
           "extractive": lambda q: {"answer": "", "sources": ["x"], "seconds": 0.1, "retrieval_seconds": 0.5}}
    rows = rrf.run_items(items, fns)
    results = rrf.write_outputs(tmp_path, "dev", rows, {"split": "dev"})
    lines = [json.loads(l) for l in (tmp_path / "rag_final_dev_generation_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines == [{"id": "A1", "answer": "g q1"}, {"id": "A2", "answer": "g q2"}]
    assert results["summary"]["generation"]["median_seconds"] == 1.5
    assert results["summary"]["extractive"]["n_empty_answers"] == 2  # đầu ra rỗng được đếm để phát hiện sớm
    saved = json.loads((tmp_path / "rag_final_dev_results.json").read_text(encoding="utf-8"))
    assert saved["answers_sha256_12"].keys() == set(fns)


def test_resolve_commit_prefers_commit_file(tmp_path, monkeypatch):
    monkeypatch.setattr(rrf, "ROOT", tmp_path)
    (tmp_path / "COMMIT").write_text("abc123\n", encoding="utf-8")
    monkeypatch.setenv("GIT_COMMIT", "from-env")
    assert rrf.resolve_commit() == "abc123"
    (tmp_path / "COMMIT").unlink()
    assert rrf.resolve_commit() == "from-env"


def test_wandb_name_and_summary_flattening():
    assert rrf.wandb_run_name("dev", 0) == "C_qwen2.5-7b-phobert-v2_rag-final-dev_seed0"
    assert rrf.flatten_summary({"generation": {"median_seconds": 1.8}, "extractive": {"n_items": 30}}) == {
        "generation/median_seconds": 1.8, "extractive/n_items": 30}


def test_log_to_wandb_sets_summary_and_artifact(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    calls = {}

    class FakeRun:
        summary = {}

        def log_artifact(self, artifact):
            calls["files"] = [e.path for e in artifact.manifest.entries.values()] if hasattr(artifact, "manifest") else None
            calls["artifact"] = True

        def finish(self):
            calls["finished"] = True

    def fake_init(name, job_type, config=None):
        calls.update(name=name, job_type=job_type, config=config)
        return FakeRun()

    monkeypatch.setattr("src.tracking.init_run", fake_init)
    items = [{"id": "A1", "question": "q", "in_scope": True}]
    fns = {m: (lambda q: {"answer": "a", "sources": [], "seconds": 1.0, "retrieval_seconds": 0.1}) for m in rrf.MODES}
    results = rrf.write_outputs(tmp_path, "dev", rrf.run_items(items, fns),
                                {"split": "dev", "config": cfg(True), "git_commit": "abc"})
    run = rrf.log_to_wandb(results, tmp_path, "dev")
    assert calls["name"].endswith("rag-final-dev_seed0") and calls["job_type"] == "rag_final_eval"
    assert calls["config"]["git_commit"] == "abc" and calls["finished"] and calls["artifact"]
    assert run.summary["generation/n_items"] == 1


def test_test_run_does_not_upload_answers_to_wandb(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    calls = []

    class FakeRun:
        summary = {}

        def log_artifact(self, artifact):
            calls.append("artifact")

        def finish(self):
            calls.append("finish")

    monkeypatch.setattr("src.tracking.init_run", lambda name, job_type, config=None: FakeRun())
    fns = {"generation": lambda q: {"answer": "a", "sources": [], "invalid_citations": [4]}}
    rows = rrf.run_items([{"id": "T1", "question": "q", "in_scope": True}], fns)
    results = rrf.write_outputs(tmp_path, "test", rows, {"split": "test", "config": cfg(True)})
    assert results["summary"]["generation"]["n_invalid_citation_answers"] == 1
    rrf.log_to_wandb(results, tmp_path, "test")
    assert calls == ["finish"]  # đáp án test không rời máy chạy trong lúc chấm mù


def test_preflight_reports_only_failing_chunks():
    spec2 = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight_reader.py")
    preflight = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(preflight)

    def extract(question, contexts):
        if contexts[0]["id"] == "bad":
            raise ValueError("Cannot align token")
        return {}

    failed = preflight.check_chunks(extract, [{"id": "ok", "text": "a"}, {"id": "bad", "text": "b"}])
    assert [f[0] for f in failed] == ["bad"]


def test_test_split_rejects_changed_config_values(tmp_path):
    changed = cfg(True)
    changed["retrieval"]["top_k"] = 5
    with pytest.raises(RuntimeError, match="retrieval"):
        rrf.check_run_allowed("test", changed, tmp_path, True, False)
    rrf.check_run_allowed("dev", changed, tmp_path, False, False)  # dev vẫn thử được giá trị khác


def test_check_checkpoint_reports_missing_and_changed_files(tmp_path):
    import hashlib

    (tmp_path / "a.bin").write_bytes(b"a")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"sha256": {"a.bin": hashlib.sha256(b"a").hexdigest(), "b.bin": "0" * 64}}),
                        encoding="utf-8")
    assert rrf.check_checkpoint(tmp_path, manifest)[1] == ["b.bin"]
    (tmp_path / "a.bin").write_bytes(b"x")
    assert rrf.check_checkpoint(tmp_path, manifest)[1] == ["a.bin", "b.bin"]


def test_gold_test_must_match_pinned_hash(tmp_path):
    rrf.check_gold_test(ROOT / "data" / "gold" / "gold_test.jsonl")
    (tmp_path / "g.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="đã chốt"):
        rrf.check_gold_test(tmp_path / "g.jsonl")


def test_repo_checkpoint_manifest_exists_and_lists_model_files():
    expected = json.loads(rrf.CHECKPOINT_MANIFEST.read_text(encoding="utf-8"))["sha256"]
    assert {"model.safetensors", "qa_head.pt", "vocab.txt"} <= set(expected)
    assert all(len(v) == 64 for v in expected.values())


def test_run_lock_is_exclusive_and_released(tmp_path):
    lock = tmp_path / "out" / "rag_final_test.lock"
    with rrf.run_lock(tmp_path / "out", "test"):
        with pytest.raises(RuntimeError, match="đang chạy"):
            with rrf.run_lock(tmp_path / "out", "test"):
                pass
        assert lock.exists()  # lần bị từ chối không được xóa khóa của tiến trình đang giữ
    assert not lock.exists()
    with pytest.raises(KeyError):
        with rrf.run_lock(tmp_path / "out", "test"):
            raise KeyError("lỗi giữa chừng")
    assert not lock.exists()


def test_main_stops_before_loading_anything_when_locked(tmp_path):
    args = ["--split", "dev", "--checkpoint", str(tmp_path), "--out-dir", str(tmp_path / "out")]
    with rrf.run_lock(tmp_path / "out", "dev"):
        with pytest.raises(RuntimeError, match="đang chạy"):
            rrf.main(args)


def test_interrupted_write_leaves_no_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "x.json"
    rrf.write_atomic(target, "cũ\n")

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(rrf.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rrf.write_atomic(target, "mới\n")
    assert target.read_text(encoding="utf-8") == "cũ\n"
