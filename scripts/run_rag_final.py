"""Chạy các cấu hình của Bảng 3 (trừ B2, chạy bằng `scripts/run_b2.py`) trên một split của tập 100 câu.

| Chế độ (tên file) | Cấu hình |
|---|---|
| `generation` | RAG cuối: hybrid, Qwen2.5-7B, prompt `constrained` |
| `basic` | RAG cơ bản: như trên, prompt `unconstrained` |
| `extractive` | hybrid + PhoBERT |
| `b1` | BM25 + PhoBERT |

Dùng cho lần chạy test duy nhất (Tuần 5, T2) và cho lần chạy thử trên dev. Trên Kaggle GPU, từ gốc repo:

    python scripts/run_rag_final.py --split dev  --checkpoint <best_model> --vncorenlp <thư mục> --out-dir out/dev
    python scripts/run_rag_final.py --split test --checkpoint <best_model> --vncorenlp <thư mục> --out-dir out/test \\
        --confirm-single-test-run

`basic` và `b1` dùng cùng `top_k`, tham số sinh và ngưỡng từ chối trong file cấu hình.

Ghi vào `--out-dir`: `rag_final_<split>_<chế độ>_answers.jsonl` (khóa `id`, `answer`; đầu vào của
`scripts/grading_tool.py export`) và `rag_final_<split>_results.json` (cấu hình, mã băm, từng câu, độ trễ).
Không chạy lại trên test: script từ chối khi cấu hình chưa `frozen`, khi thiếu `--confirm-single-test-run`
hoặc khi `--out-dir` đã có kết quả của split đó. Chốt cuối chỉ chống chạy lại vào cùng thư mục: đổi `--out-dir`
hoặc mở phiên khác vẫn chạy được, nên việc test chỉ chạy một lần được kiểm soát theo quy trình, script không tự
bảo đảm. Trên test, script còn từ chối khi giá trị cấu hình khác bản đã
chốt (`FROZEN_CONFIG`), gold test khác bản đã chốt, hoặc checkpoint khác `configs/phobert_v2_checkpoint.json`.

Khóa độc quyền `rag_final_<split>.lock` trong `--out-dir` chặn hai tiến trình cùng chạy vào một thư mục. Mỗi file
kết quả được ghi qua file tạm rồi đổi tên; `rag_final_<split>_results.json` được ghi cuối cùng. Việc ghi bị ngắt
giữa chừng để lại các file đáp án nguyên vẹn nhưng thiếu file kết quả, và trên test vẫn bị chặn chạy lại.

`--wandb` ghi một run lên W&B (entity/project của nhóm, `src/tracking.py`): cấu hình, mã băm, tổng hợp độ trễ
và, riêng với dev, các file đáp án dưới
dạng artifact (đáp án test không tải lên khi chưa chấm xong). Cần biến môi trường WANDB_API_KEY (Kaggle: Add-ons > Secrets).
Commit ghi vào kết quả lấy từ file `COMMIT` ở gốc repo (Dataset dựng bằng build_kaggle_dataset_test.sh) nếu có.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = ROOT / "configs" / "rag_final.json"
GOLD_DIR = ROOT / "data" / "gold"
SPLIT_FILE = ROOT / "data" / "splits" / "gold_split.json"
MODES = ("generation", "basic", "extractive", "b1")
BASIC_PROMPT = "unconstrained"
CHECKPOINT_MANIFEST = ROOT / "configs" / "phobert_v2_checkpoint.json"
FROZEN_CONFIG = {"retrieval": {"top_k": 3, "rrf_k": 60, "title_rerank": False},
                 "generation": {"prompt": "constrained", "max_new_tokens": 256, "max_retries": 2, "seed": 0},
                 "extractive": {"null_threshold": 0.0}}
GOLD_TEST_SHA256 = "43a0aa1b8ee585d8c9cd7e35cc8a876adea6d37f04377b7d4ed56315fdea693a"  # tính trên byte LF
CONFIG_KEYS = {"retrieval": {"top_k", "rrf_k", "title_rerank"},
               "generation": {"prompt", "max_new_tokens", "max_retries", "seed"},
               "extractive": {"null_threshold"}}


def sha12(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def load_config(path: Path) -> dict:
    """Đọc cấu hình và kiểm tra đủ khóa, đúng kiểu; lỗi ném ValueError."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg.get("frozen"), bool):
        raise ValueError("cấu hình thiếu khóa boolean 'frozen'")
    for section, keys in CONFIG_KEYS.items():
        missing = keys - set(cfg.get(section, {}))
        if missing:
            raise ValueError(f"cấu hình thiếu {section}.{sorted(missing)}")
    if cfg["generation"]["prompt"] != "constrained":
        raise ValueError("prompt cuối phải là 'constrained' (xem docs/results/prompt_ablation_dev/README.md)")
    return cfg


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_checkpoint(checkpoint: Path, manifest: Path = CHECKPOINT_MANIFEST) -> tuple[dict, list[str]]:
    """SHA-256 từng file của checkpoint và danh sách file thiếu hoặc khác manifest."""
    expected = json.loads(Path(manifest).read_text(encoding="utf-8"))["sha256"]
    actual = {name: sha256_file(Path(checkpoint) / name) for name in expected if (Path(checkpoint) / name).is_file()}
    return actual, sorted(name for name in expected if actual.get(name) != expected[name])


def check_gold_test(path: Path, expected: str = GOLD_TEST_SHA256) -> None:
    if hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise RuntimeError(f"{path} khác bản gold test đã chốt")


def output_paths(out_dir: Path, split: str) -> dict:
    paths = {m: Path(out_dir) / f"rag_final_{split}_{m}_answers.jsonl" for m in MODES}
    paths["results"] = Path(out_dir) / f"rag_final_{split}_results.json"
    return paths


def check_run_allowed(split: str, cfg: dict, out_dir: Path, confirm_test: bool, overwrite: bool) -> None:
    """Chặn chạy test khi chưa chốt cấu hình hoặc đã có kết quả; ném RuntimeError kèm lý do."""
    existing = [p.name for p in output_paths(out_dir, split).values() if p.exists()]
    if split == "test":
        if not cfg["frozen"]:
            raise RuntimeError("cấu hình chưa frozen: chỉ đặt frozen = true sau khi cả nhóm chốt ở experiment freeze")
        changed = [s for s, values in FROZEN_CONFIG.items() if cfg.get(s) != values]
        if changed:
            raise RuntimeError(f"cấu hình khác bản đã chốt ở mục {changed}; không chạy test")
        if not confirm_test:
            raise RuntimeError("test chỉ được chạy một lần: thêm --confirm-single-test-run")
        if existing:
            raise RuntimeError(f"{out_dir} đã có kết quả test ({existing}); không chạy lại trên test")
    elif existing and not overwrite:
        raise RuntimeError(f"{out_dir} đã có kết quả ({existing}); dùng --overwrite hoặc thư mục khác")


@contextlib.contextmanager
def run_lock(out_dir: Path, split: str):
    """Giữ khóa độc quyền của một split trong `out_dir` suốt lần chạy; đã có khóa thì ném RuntimeError."""
    path = Path(out_dir) / f"rag_final_{split}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"đã có tiến trình đang chạy vào thư mục này (khóa {path}); "
                           "chỉ xóa khóa khi chắc chắn tiến trình đó đã dừng") from None
    try:
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_items(split: str, gold_dir: Path = GOLD_DIR, split_file: Path = SPLIT_FILE) -> list[dict]:
    """Đọc gold của split, sắp theo id, và kiểm tra khớp `data/splits/gold_split.json`."""
    with open(Path(gold_dir) / f"gold_{split}.jsonl", encoding="utf-8-sig") as f:
        items = sorted((json.loads(line) for line in f if line.strip()), key=lambda x: x["id"])
    dev_ids = set(json.loads(Path(split_file).read_text(encoding="utf-8"))["dev_ids"])
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"gold_{split}.jsonl có id trùng")
    if split == "dev" and set(ids) != dev_ids:
        raise ValueError("id trong gold_dev.jsonl không khớp dev_ids của gold_split.json")
    if split == "test" and set(ids) & dev_ids:
        raise ValueError("gold_test.jsonl chứa id thuộc dev_ids của gold_split.json")
    if any(i.get("split") != split for i in items):
        raise ValueError(f"gold_{split}.jsonl có câu không thuộc split {split}")
    return items


def run_items(items: list[dict], answer_fns: dict) -> dict:
    """Chạy từng chế độ trên từng câu; `answer_fns[mode](question)` trả dict có `answer`, `sources`."""
    rows = {mode: [] for mode in answer_fns}
    for n, item in enumerate(items, start=1):
        print(f"[{n}/{len(items)}]", flush=True)  # chỉ báo tiến độ, không in câu hỏi hay câu trả lời
        for mode, fn in answer_fns.items():
            res = fn(item["question"])
            rows[mode].append({"id": item["id"], "in_scope": bool(item["in_scope"]), "question": item["question"],
                               "answer": res["answer"], "sources": res["sources"], "result": res})
    return rows


def summarize(rows: list[dict]) -> dict:
    seconds = [r["result"].get("seconds", 0.0) + r["result"].get("retrieval_seconds", 0.0) for r in rows]
    return {"n_items": len(rows), "n_empty_answers": sum(not r["answer"].strip() for r in rows),
            "median_seconds": round(statistics.median(seconds), 2), "max_seconds": round(max(seconds), 2),
            "n_invalid_citation_answers": sum(bool(r["result"].get("invalid_citations")) for r in rows)}


def write_outputs(out_dir: Path, split: str, rows: dict, meta: dict) -> dict:
    paths = output_paths(out_dir, split)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    answer_sha = {}
    for mode, mode_rows in rows.items():
        write_atomic(paths[mode], "".join(
            json.dumps({"id": r["id"], "answer": r["answer"]}, ensure_ascii=False) + "\n" for r in mode_rows))
        answer_sha[mode] = sha12(paths[mode])
    results = {**meta, "answers_sha256_12": answer_sha,
               "summary": {m: summarize(r) for m, r in rows.items()}, "items": rows}
    write_atomic(paths["results"], json.dumps(results, ensure_ascii=False, indent=2, default=str))
    return results


def resolve_commit() -> str:
    """Commit của mã đang chạy: file COMMIT (Dataset Kaggle) trước, rồi GIT_COMMIT hoặc `git rev-parse`."""
    marker = ROOT / "COMMIT"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip():
        return marker.read_text(encoding="utf-8").strip()
    from src.tracking import git_commit_hash

    return git_commit_hash()


def wandb_run_name(split: str, seed: int) -> str:
    return f"C_qwen2.5-7b-phobert-v2_rag-final-{split}_seed{seed}"


def flatten_summary(summary: dict) -> dict:
    return {f"{mode}/{key}": value for mode, stats in summary.items() for key, value in stats.items()}


def environment(torch) -> dict:
    """Phiên bản thư viện, GPU và VRAM đỉnh (GB, của cả tiến trình, mọi chế độ)."""
    from importlib import metadata

    env = {}
    for name in ("transformers", "torch", "accelerate", "bitsandbytes", "sentence-transformers", "rank-bm25"):
        try:
            env[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            env[name] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    return env


def log_to_wandb(results: dict, out_dir: Path, split: str, extra_config: dict | None = None):
    """Ghi một run: cấu hình, tổng hợp (run.summary) và các file đáp án (artifact). Trả về run đã kết thúc."""
    from src.tracking import init_run

    cfg = {k: results[k] for k in ("split", "git_commit", "config", "config_sha256_12", "gold_sha256_12",
                                    "answers_sha256_12", "n_chunks", "model_id", "model_revision",
                                    "checkpoint_qa_head_sha256_12")
           if k in results}
    cfg.update(extra_config or {})
    run = init_run(wandb_run_name(split, results["config"]["generation"]["seed"]), "rag_final_eval", config=cfg)
    for key, value in flatten_summary(results["summary"]).items():
        run.summary[key] = value
    import wandb

    if split != "test":  # đáp án test không lên W&B của nhóm vì ba người chấm mù chưa nộp phiếu
        artifact = wandb.Artifact(f"rag_final_{split}_answers", type="rag_answers")
        for path in output_paths(out_dir, split).values():
            artifact.add_file(str(path))
        run.log_artifact(artifact)
    run.finish()
    return run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--checkpoint", type=Path, required=True, help="thư mục best_model của PhoBERT")
    p.add_argument("--vncorenlp", type=Path, default=ROOT / "data/raw/vncorenlp")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--confirm-single-test-run", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="chỉ cho split dev")
    p.add_argument("--wandb", action="store_true", help="ghi run và artifact lên W&B sau khi xong")
    args = p.parse_args(argv)
    # VnCoreNLP đổi thư mục làm việc khi khởi động; đường dẫn tương đối phải được giải trước đó.
    for name in ("config", "checkpoint", "vncorenlp", "out_dir"):
        setattr(args, name, getattr(args, name).resolve())

    cfg = load_config(args.config)
    with run_lock(args.out_dir, args.split):  # giữ khóa trước khi kiểm, để hai tiến trình không cùng qua chốt
        check_run_allowed(args.split, cfg, args.out_dir, args.confirm_single_test_run, args.overwrite)
        return _run(args, cfg)


def _run(args, cfg: dict) -> int:
    if args.split == "test":
        check_gold_test(GOLD_DIR / "gold_test.jsonl")
    items = load_items(args.split)
    checkpoint_sha, differing = check_checkpoint(args.checkpoint)
    if differing:
        message = f"checkpoint khác PhoBERT V2 chính thức ở: {', '.join(differing)}"
        if args.split == "test":
            raise RuntimeError(message)
        print(f"CẢNH BÁO: {message}", file=sys.stderr)
    if args.wandb and not os.environ.get("WANDB_API_KEY") and os.environ.get("WANDB_MODE") != "offline":
        raise RuntimeError("--wandb cần WANDB_API_KEY (Kaggle: Add-ons > Secrets) trước khi chạy mô hình")

    import torch
    from scripts.run_eval import load_bm25, load_dense, load_doc_titles
    from src.extractive import load_extractive_reader, make_extract_fn
    from src.generate import MODEL_ID, MODEL_REVISION, SYSTEM_PROMPTS, load_model, make_generate_fn
    from src.pipeline import answer_question, answer_question_bm25_extractive, answer_question_extractive

    ret, gen = cfg["retrieval"], cfg["generation"]
    bm25, dense = load_bm25("domain"), load_dense("domain")
    chunk_texts = {i["id"]: i["text"] for i in json.loads(
        (ROOT / "data/index/domain/chunks_meta.json").read_text(encoding="utf-8"))}
    doc_titles = load_doc_titles("domain") if ret["title_rerank"] else None
    retrieval = dict(top_k=ret["top_k"], rrf_k=ret["rrf_k"], doc_titles=doc_titles)

    # Kiểm các file đọc sau khi chạy xong ngay từ đầu, để không mất kết quả vì thiếu file.
    qa_head_sha = sha12(args.checkpoint / "qa_head.pt")
    gold_sha = sha12(GOLD_DIR / f"gold_{args.split}.jsonl")

    torch.manual_seed(gen["seed"])
    model, tokenizer = load_model()
    generate_fn = make_generate_fn(model, tokenizer, max_new_tokens=gen["max_new_tokens"])
    reader = load_extractive_reader(args.checkpoint, args.vncorenlp)
    extract_fn = make_extract_fn(reader, null_threshold=cfg["extractive"]["null_threshold"])

    def generate_with(prompt):
        def one(q):
            torch.manual_seed(gen["seed"])  # lần sinh lại do lẫn CJK lấy mẫu từ cùng trạng thái RNG
            return answer_question(generate_fn, bm25, dense, chunk_texts, q, max_retries=gen["max_retries"],
                                   prompt=prompt, **retrieval)
        return one

    answer_fns = {
        "generation": generate_with(gen["prompt"]),
        "basic": generate_with(BASIC_PROMPT),
        "extractive": lambda q: answer_question_extractive(extract_fn, bm25, dense, chunk_texts, q, **retrieval),
        "b1": lambda q: answer_question_bm25_extractive(extract_fn, bm25, chunk_texts, q, top_k=ret["top_k"]),
    }
    rows = run_items(items, answer_fns)
    meta = {"split": args.split, "git_commit": resolve_commit(), "config": cfg, "config_sha256_12": sha12(args.config),
            "gold_sha256_12": gold_sha, "n_chunks": len(chunk_texts),
            "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha,
            "checkpoint_is_official_v2": not differing,
            "checkpoint_qa_head_sha256_12": qa_head_sha, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "system_prompt": SYSTEM_PROMPTS[gen["prompt"]], "system_prompt_basic": SYSTEM_PROMPTS[BASIC_PROMPT],
            "env": environment(torch)}
    results = write_outputs(args.out_dir, args.split, rows, meta)
    print(json.dumps(results["summary"], ensure_ascii=False, indent=2))
    if args.wandb:
        # Đáp án đã ghi xong; lỗi W&B không được làm lần chạy bị coi là hỏng rồi chạy lại trên test.
        try:
            run = log_to_wandb(results, args.out_dir, args.split)
            print("W&B:", getattr(run, "url", None))
        except Exception as exc:  # noqa: BLE001
            print(f"CẢNH BÁO: không ghi được W&B ({exc}). Kết quả đã lưu ở {args.out_dir}; không chạy lại.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
